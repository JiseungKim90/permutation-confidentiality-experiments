# Replay through Safhire

Checks that the public Safhire implementation
([sacs-epfl/SAFHIRE](https://github.com/sacs-epfl/SAFHIRE), commit `fa63c005`)
returns the same replies as the simulator for recorded attack sessions.

```bash
bash safhire_replay/run.sh /path/to/out 4-19
```

Run from the `tdsc` directory after `python3 scripts/download_inputs.py`.
The script installs Julia 1.11.6 (checksum-verified) and Safhire under the
output directory, reruns the frozen extraction of `heldout-r20-4` and
`dev-r20-4a` while recording sessions 1-40 and every 125th later session,
and evaluates the recorded sessions with Safhire in the clear and under
encryption. Each replay prints one `RESULT` line; any differing reply prints
a `MISMATCH` line.

- `capture/sitecustomize.py`: records each round's client message, server
  permutations and reply. It reads the session's permutations and does not
  draw randomness.
- `prep.py`: converts the integer model and recorded sessions to Safhire's
  array layout.
- `replay.jl`: evaluates the sessions with Safhire's encryption, layer and
  decryption routines. The projection shortcut takes a stride argument
  (Safhire uses stride 2), so an integer identity-shortcut coefficient is a
  diagonal 1x1 kernel with stride 1.

The classifier round is not compared: the simulator pools inside that round,
Safhire in a separate round.

Expected output: `../reference/safhire_replay/results.txt`.
