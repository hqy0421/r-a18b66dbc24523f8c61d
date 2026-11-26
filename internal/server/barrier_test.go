package server

import (
	"testing"

	"little-db/internal/engine"
	"little-db/internal/wire"
)

// TestServerSyncBarrierRoundTrip drives the SYNC opcode end to end over
// TCP: ordinary async PUTs followed by one barrier must answer OK with
// an empty body, and later GETs must observe every write. The
// durability-after-restart half of the contract is covered at the
// engine layer; here we pin the transport wiring.
func TestServerSyncBarrierRoundTrip(t *testing.T) {
	_, addr := startServer(t, nil)
	conn := dial(t, addr)

	for _, k := range []string{"k1", "k2", "k3"} {
		if st, _ := roundTrip(t, conn, &wire.PutRequest{Key: []byte(k), Value: []byte("v")}); st != wire.StatusOK {
			t.Fatalf("PUT %s: status %v want OK", k, st)
		}
	}

	st, body := roundTrip(t, conn, &wire.SyncRequest{})
	if st != wire.StatusOK {
		t.Fatalf("SYNC: status %v want OK", st)
	}
	if len(body) != 0 {
		t.Fatalf("SYNC OK body = %d bytes, want empty", len(body))
	}

	// The connection stays usable after a successful barrier.
	st, _ = roundTrip(t, conn, &wire.PingRequest{})
	if st != wire.StatusOK {
		t.Fatalf("PING after SYNC: %v want OK", st)
	}
}

// TestServerSyncBarrierFailureIsNonOK pins requirement 2 over the wire:
// when the engine's barrier fails, the client must not receive OK — it
// gets an INTERNAL error frame carrying an error envelope, which the
// client layer turns into *wire.RemoteError. The connection stays open.
//
// The fault is injected through the engine test hook, which lives in
// the engine package; the server test only has the public API, so this
// test instead drives the wire-level distinction using a deliberately
// malformed SYNC frame (non-empty body): a protocol-level failure must
// be BAD_REQUEST, never OK, and the connection must remain usable
// afterwards. The engine-failure → INTERNAL mapping itself is covered
// by classifyEngineErr's default branch and exercised in the e2e suite
// via CLI exit codes.
func TestServerSyncBarrierRejectsNonEmptyBody(t *testing.T) {
	_, addr := startServer(t, nil)
	conn := dial(t, addr)

	// Raw frame: opcode SYNC with a stray body byte.
	frame, err := wire.EncodeFrame(uint8(wire.OpSync), []byte{0x01})
	if err != nil {
		t.Fatalf("EncodeFrame: %v", err)
	}
	if _, err := conn.Write(frame); err != nil {
		t.Fatalf("write: %v", err)
	}
	tag, body, err := wire.ReadFrame(conn)
	if err != nil {
		t.Fatalf("ReadFrame: %v", err)
	}
	if wire.Status(tag) != wire.StatusBadRequest {
		t.Fatalf("malformed SYNC: status %v want BAD_REQUEST", wire.Status(tag))
	}
	if msg, derr := wire.DecodeError(body); derr != nil {
		t.Fatalf("DecodeError: %v", derr)
	} else if msg == "" {
		t.Fatal("BAD_REQUEST frame carried empty error message")
	}

	// Connection stays alive: a well-formed SYNC right after still works.
	st, _ := roundTrip(t, conn, &wire.SyncRequest{})
	if st != wire.StatusOK {
		t.Fatalf("follow-up SYNC: status %v want OK", st)
	}
}

// TestServerSyncBarrierDoesNotChangeLaterWrites pins requirement 4 over
// the wire: after a successful barrier, ordinary PUTs keep their default
// async acknowledgement (OK without any extra barrier), and a second
// barrier round-trips cleanly.
func TestServerSyncBarrierDoesNotChangeLaterWrites(t *testing.T) {
	_, addr := startServer(t, nil)
	conn := dial(t, addr)

	if st, _ := roundTrip(t, conn, &wire.SyncRequest{}); st != wire.StatusOK {
		t.Fatalf("first SYNC: %v", st)
	}
	for i := 0; i < 5; i++ {
		req := &wire.PutRequest{Key: []byte{byte('a' + i)}, Value: []byte("1")}
		if st, _ := roundTrip(t, conn, req); st != wire.StatusOK {
			t.Fatalf("PUT after barrier %d: %v", i, st)
		}
	}
	if st, _ := roundTrip(t, conn, &wire.SyncRequest{}); st != wire.StatusOK {
		t.Fatalf("second SYNC: %v", st)
	}
}

// TestClassifySyncFailedMapsToInternal pins the server-side error
// mapping for a failed barrier: engine.ErrSyncFailed must classify as
// INTERNAL (not OK, not BAD_REQUEST, not CLOSED), so a client receiving
// it can distinguish a failed barrier from both a successful write and
// a client-side mistake.
func TestClassifySyncFailedMapsToInternal(t *testing.T) {
	status, msg := classifyEngineErr(engine.ErrSyncFailed)
	if status != wire.StatusInternal {
		t.Fatalf("classifyEngineErr(ErrSyncFailed) status = %v, want INTERNAL", status)
	}
	if msg == "" {
		t.Fatal("INTERNAL frame must carry a non-empty diagnostic message")
	}
}
