# SoloMic TSE Lab

This folder is the offline lab for target speaker extraction experiments.

Recommended first loop:

1. Collect clean target speech.
2. Build synthetic mixtures from target speech, other speakers, and noise.
3. Train a small 16 kHz model.
4. Evaluate generated audio before integrating anything into the real-time app.

The real-time app should only consume a model after the offline evaluation is clearly useful.
