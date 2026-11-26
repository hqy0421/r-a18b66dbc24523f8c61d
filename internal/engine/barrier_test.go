package engine

import (
	"bytes"
	"errors"
	"fmt"
	"sync"
	"testing"
)

// reopenDB closes db and reopens the same directory, returning the new
// handle. Used by the barrier tests to prove durability across an
// engine restart (the fsync barrier's whole purpose).
func reopenDB(t *testing.T, db *DB, opts Options) *DB {
	t.Helper()
	if err := db.Close(); err != nil {
		t.Fatalf("Close before reopen: %v", err)
	}
	reopened, err := Open(opts)
	if err != nil {
		t.Fatalf("reopen: %v", err)
	}
	t.Cleanup(func() { _ = reopened.Close() })
	return reopened
}

// TestSyncBarrierMakesAsyncWritesRecoverable is the core barrier
// contract: with SyncOnPut=false (the default), ordinary Puts only
// reach the page cache, but a successful Sync must make every
// previously acknowledged write recoverable after the engine is closed
// and reopened — including Delete tombstones and BatchPut entries.
func TestSyncBarrierMakesAsyncWritesRecoverable(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, SyncOnPut: false})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	if err := db.Put([]byte("alpha"), []byte("one")); err != nil {
		t.Fatalf("Put alpha: %v", err)
	}
	if err := db.Put([]byte("beta"), []byte("two")); err != nil {
		t.Fatalf("Put beta: %v", err)
	}
	if err := db.BatchPut([]BatchEntry{
		{Key: []byte("gamma"), Value: []byte("three")},
		{Key: []byte("alpha"), Delete: true},
	}); err != nil {
		t.Fatalf("BatchPut: %v", err)
	}
	if err := db.Delete([]byte("beta")); err != nil {
		t.Fatalf("Delete beta: %v", err)
	}

	// The explicit barrier at the end of the load phase.
	if err := db.Sync(); err != nil {
		t.Fatalf("Sync: %v", err)
	}

	db2 := reopenDB(t, db, Options{Dir: dir, SyncOnPut: false})

	// alpha and beta were deleted before the barrier; gamma survives.
	if _, err := db2.Get([]byte("alpha")); !errors.Is(err, ErrKeyNotFound) {
		t.Fatalf("alpha after reopen: want ErrKeyNotFound, got %v", err)
	}
	if _, err := db2.Get([]byte("beta")); !errors.Is(err, ErrKeyNotFound) {
		t.Fatalf("beta after reopen: want ErrKeyNotFound, got %v", err)
	}
	got, err := db2.Get([]byte("gamma"))
	if err != nil {
		t.Fatalf("gamma after reopen: %v", err)
	}
	if string(got) != "three" {
		t.Fatalf("gamma = %q, want %q", got, "three")
	}
}

// TestSyncBarrierCoversRotatedSegments pins the requirement that a
// barrier covers batches which rotated through one or more segments
// before the barrier was issued. Rotation persists the sealed segment
// and the manifest; the barrier fsyncs the active segment — together
// every segment holding acknowledged data must be durable.
func TestSyncBarrierCoversRotatedSegments(t *testing.T) {
	dir := t.TempDir()
	// Tiny rotation threshold so a handful of writes spans many segments.
	db, err := Open(Options{Dir: dir, SyncOnPut: false, MaxSegmentSize: 256})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	const n = 40
	value := bytes.Repeat([]byte("v"), 100) // each Put rotates at least once
	for i := 0; i < n; i++ {
		key := []byte(fmt.Sprintf("key-%02d", i))
		if err := db.Put(key, value); err != nil {
			t.Fatalf("Put %d: %v", i, err)
		}
	}

	if err := db.Sync(); err != nil {
		t.Fatalf("Sync after rotations: %v", err)
	}

	db2 := reopenDB(t, db, Options{Dir: dir, MaxSegmentSize: 256})
	for i := 0; i < n; i++ {
		key := []byte(fmt.Sprintf("key-%02d", i))
		got, err := db2.Get(key)
		if err != nil {
			t.Fatalf("Get %q after reopen: %v", key, err)
		}
		if !bytes.Equal(got, value) {
			t.Fatalf("Get %q = %d bytes, want %d", key, len(got), len(value))
		}
	}
}

// TestSyncBarrierFailureIsDistinct pins the failure contract: when any
// sync required by the barrier fails, Sync returns an error wrapping
// ErrSyncFailed (never nil), the result is distinguishable from a
// successful write, the engine stays open, and subsequent ordinary
// async requests keep their default acknowledgement semantics.
func TestSyncBarrierFailureIsDistinct(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, SyncOnPut: false})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	if err := db.Put([]byte("k1"), []byte("v1")); err != nil {
		t.Fatalf("Put: %v", err)
	}

	injected := errors.New("simulated fsync failure")
	testBarrierSyncHook = func() error { return injected }
	t.Cleanup(func() { testBarrierSyncHook = nil })

	err = db.Sync()
	if !errors.Is(err, ErrSyncFailed) {
		t.Fatalf("Sync on injected fsync failure: want ErrSyncFailed, got %v", err)
	}
	if !errors.Is(err, injected) {
		t.Fatalf("Sync error must wrap the underlying cause, got %v", err)
	}

	// Disarm and prove the engine is neither closed nor write-disabled:
	// a later ordinary Put still succeeds with its default async
	// acknowledgement, and a later barrier succeeds.
	testBarrierSyncHook = nil
	if err := db.Put([]byte("k2"), []byte("v2")); err != nil {
		t.Fatalf("Put after failed barrier must still work: %v", err)
	}
	if err := db.Sync(); err != nil {
		t.Fatalf("follow-up Sync: %v", err)
	}
	got, err := db.Get([]byte("k2"))
	if err != nil || string(got) != "v2" {
		t.Fatalf("Get k2 after recovery: %v %q", err, got)
	}
}

// TestSyncBarrierOnIdleEngine verifies that a barrier with no preceding
// appends still performs a flush+fsync and succeeds (and that its
// failure path fires even when the burst appended nothing).
func TestSyncBarrierOnIdleEngine(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, SyncOnPut: false})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	if err := db.Sync(); err != nil {
		t.Fatalf("idle Sync: %v", err)
	}

	injected := errors.New("simulated fsync failure")
	testBarrierSyncHook = func() error { return injected }
	t.Cleanup(func() { testBarrierSyncHook = nil })
	if err := db.Sync(); !errors.Is(err, ErrSyncFailed) {
		t.Fatalf("idle Sync with injected failure: want ErrSyncFailed, got %v", err)
	}
}

// TestSyncBarrierDoesNotChangeAsyncAckSemantics pins requirement 4:
// ordinary writes after a successful barrier must NOT start syncing.
// Under SyncOnPut=false they continue to return without waiting on an
// fsync, and the engine's configuration is untouched. We assert this
// structurally by issuing many writes between two barriers and
// confirming they all succeed quickly with no behaviour change, and
// that SyncOnPut is still false.
func TestSyncBarrierDoesNotChangeAsyncAckSemantics(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, SyncOnPut: false, MaxSegmentSize: 256})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	for round := 0; round < 3; round++ {
		for i := 0; i < 10; i++ {
			if err := db.Put([]byte(fmt.Sprintf("r%d-k%d", round, i)), []byte("x")); err != nil {
				t.Fatalf("round %d Put %d: %v", round, i, err)
			}
		}
		if err := db.Sync(); err != nil {
			t.Fatalf("round %d Sync: %v", round, err)
		}
		if db.opts.SyncOnPut {
			t.Fatal("Sync flipped SyncOnPut; async acknowledgement semantics changed")
		}
	}
}

// TestSyncBarrierIsOrderedBeforeLaterWrites verifies the writer-side
// ordering guarantee: all writes that completed before Sync was
// enqueued are included in the barrier's fsync. We interleave Puts and
// Syncs from multiple goroutines; every Put that returned before its
// phase's Sync must be recoverable after reopen.
func TestSyncBarrierIsOrderedBeforeLaterWrites(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, SyncOnPut: false})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	const phases = 5
	const perPhase = 20
	var wg sync.WaitGroup
	for p := 0; p < phases; p++ {
		// Writers of the phase.
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func(p, w int) {
				defer wg.Done()
				for i := 0; i < perPhase; i++ {
					key := []byte(fmt.Sprintf("p%d-w%d-k%d", p, w, i))
					if err := db.Put(key, []byte("durable")); err != nil {
						t.Errorf("Put %s: %v", key, err)
					}
				}
			}(p, w)
		}
		wg.Wait()
		// Barrier after every writer of the phase has been acknowledged.
		if err := db.Sync(); err != nil {
			t.Fatalf("phase %d Sync: %v", p, err)
		}
	}

	db2 := reopenDB(t, db, Options{Dir: dir})
	for p := 0; p < phases; p++ {
		for w := 0; w < 4; w++ {
			for i := 0; i < perPhase; i++ {
				key := []byte(fmt.Sprintf("p%d-w%d-k%d", p, w, i))
				if _, err := db2.Get(key); err != nil {
					t.Fatalf("barrier-ordered key %q missing after reopen: %v", key, err)
				}
			}
		}
	}
}

// TestSyncBarrierAcrossCompaction extends the rotation coverage to the
// other segment-lifecycle event: a load phase that rotates, then runs
// a manual compaction (which rewrites sealed segments into a merged
// segment with a higher id and swaps the manifest), then issues the
// barrier. Every acknowledged write must still be recoverable after
// reopen, and the barrier itself must succeed without disturbing the
// compacted layout.
func TestSyncBarrierAcrossCompaction(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{Dir: dir, SyncOnPut: false, MaxSegmentSize: 256})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	const n = 30
	value := bytes.Repeat([]byte("d"), 100)
	for i := 0; i < n; i++ {
		if err := db.Put([]byte(fmt.Sprintf("k-%02d", i)), value); err != nil {
			t.Fatalf("Put %d: %v", i, err)
		}
	}
	// Overwrite half the keys and delete a quarter so compaction has
	// dead bytes and tombstones to reclaim.
	for i := 0; i < n/2; i++ {
		if err := db.Put([]byte(fmt.Sprintf("k-%02d", i)), []byte("fresh")); err != nil {
			t.Fatalf("overwrite %d: %v", i, err)
		}
	}
	for i := n / 2; i < 3*n/4; i++ {
		if err := db.Delete([]byte(fmt.Sprintf("k-%02d", i))); err != nil {
			t.Fatalf("delete %d: %v", i, err)
		}
	}

	if err := db.Compact(); err != nil {
		t.Fatalf("Compact: %v", err)
	}
	if err := db.Sync(); err != nil {
		t.Fatalf("Sync after compaction: %v", err)
	}

	db2 := reopenDB(t, db, Options{Dir: dir, MaxSegmentSize: 256})
	for i := 0; i < n; i++ {
		key := []byte(fmt.Sprintf("k-%02d", i))
		got, err := db2.Get(key)
		switch {
		case i < n/2:
			if err != nil || string(got) != "fresh" {
				t.Fatalf("key %q: got %q, %v; want fresh", key, got, err)
			}
		case i < 3*n/4:
			if !errors.Is(err, ErrKeyNotFound) {
				t.Fatalf("deleted key %q: got %v, want ErrKeyNotFound", key, err)
			}
		default:
			if err != nil || !bytes.Equal(got, value) {
				t.Fatalf("key %q: got %d bytes, %v; want original value", key, len(got), err)
			}
		}
	}
}

// TestSyncAfterWriteDisabledReturnsError pins the interaction with the
// fatal write-disabled state: a barrier issued while the engine
// refuses writes must not report success (there is nothing it can
// safely make durable), surfacing ErrWritesDisabled instead.
func TestSyncAfterWriteDisabledReturnsError(t *testing.T) {
	dir := t.TempDir()
	db, err := Open(Options{
		Dir:            dir,
		MaxSegmentSize: 256,
		SyncOnPut:      false,
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })

	if err := db.Put([]byte("seed"), bytes.Repeat([]byte("a"), 64)); err != nil {
		t.Fatalf("seed Put: %v", err)
	}

	// Force the uncertain-manifest rotation path to disable writes.
	testManifestPostRenameHook = func(string) error {
		return errors.New("simulated dir fsync failure")
	}
	t.Cleanup(func() { testManifestPostRenameHook = nil })
	err = db.Put([]byte("trigger"), bytes.Repeat([]byte("b"), 200))
	if !errors.Is(err, ErrWritesDisabled) {
		t.Fatalf("trigger Put: want ErrWritesDisabled, got %v", err)
	}

	if err := db.Sync(); !errors.Is(err, ErrWritesDisabled) {
		t.Fatalf("Sync while write-disabled: want ErrWritesDisabled, got %v", err)
	}
}
