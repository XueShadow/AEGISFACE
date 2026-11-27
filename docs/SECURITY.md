# Security and privacy notes

- This is a development starter, not a certified biometric security product.
- A webcam PAD score alone must not unlock doors, approve payments, or establish legal identity.
- The initial face detector is OpenCV Haar and is a baseline, not a production-grade detector.
- The initial decision is frame-level. It does not yet implement randomized challenge-response or temporal PAD aggregation.
- Browser camera access requires localhost or HTTPS and explicit user permission.
- Frames are processed in memory and are not saved to disk. Verification metadata is stored in SQLite.
- Do not expose the development API publicly. Add authentication, rate limits, CSRF/origin controls, TLS, monitoring, retention controls, and secure deployment configuration before internet exposure.
- Do not store face crops or raw video unless there is a documented lawful purpose, consent, retention policy, and appropriate safeguards.
- Evaluate APCER/BPCER (and optionally ACER), false acceptance/rejection, latency, and performance across lighting, cameras, skin tones, ages, and presentation-attack instruments.
- A simple blink or head-turn prompt can be replayed or synthesized. Use a cryptographically unpredictable challenge sequence and a temporal PAD model for stronger assurance.
