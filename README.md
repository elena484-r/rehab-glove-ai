# 🖐️ Connected Rehabilitation Glove — Adaptive Hand Motor Recovery

**ESIEA — 3rd-year engineering student**
Solo project · Hardware + Embedded AI · Portfolio for a biomedical/robotics engineering work-study position (alternance)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-00979D?logo=arduino&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

> ⚠️ **Research / portfolio prototype. Not a medical device, not clinically validated.** See [Known limitations](#️-known-limitations--roadmap).

## 📌 Overview

Hand motor impairment affects millions of patients across a wide spectrum of conditions: stroke (hemiplegia, spasticity), Parkinson's disease (resting tremor, bradykinesia), Guillain-Barré syndrome (peripheral motor nerve damage), post-traumatic rehabilitation (hand/wrist fractures, tendon and crush injuries) and post-surgical orthopedic recovery.

Motor re-learning relies on high-intensity, repetitive, task-specific practice (Langhorne et al., 2009). Sustaining high repetition volumes without structured, adaptive feedback is a persistent clinical challenge. This prototype does not enforce a fixed clinical volume: target repetitions per series range from 5 to 40 (see [Session structure](#session-structure)).

This project is a low-cost connected glove that:

- Measures finger flexion (5 handmade Velostat flex sensors) and grip pressure (3 FSR) in real time
- Classifies the patient's motor profile with a k-NN classifier (4 profiles) from a fixed 4-test assessment protocol
- Adapts exercise difficulty between series with a rule-based adaptive policy (fixed if/else rules, safety bounds, reward shaping computed and logged)
- Estimates the amplitude trend with a linear regression on session history
- Guides the patient with an OLED display, LED, buzzer and a single button

The pipeline has four layers (0–3). Layer 0 is signal processing; layers 1 and 3 are classical machine-learning models (k-NN, linear regression); layer 2 is a rule-based policy. The motor-assessment features are generic biomechanical quantities (amplitude, speed, tremor proxy, force, asymmetry); no condition-specific logic is implemented. The system has not been validated on any patient population.

Hardware acquisition, filtering, repetition counting and the user interface run on an ESP32. All classification, adaptation and prediction logic runs on a Raspberry Pi 5 (Flask server).

🎬 **Demo video:** [Google Drive](LIEN_À_REMPLACER)

> **Naming note.** Some source files, classes, comments, log lines and JSON fields keep historical names from an earlier design iteration: `couche2_rl_env.py`, the class `AgentRL`, the field `message_rl`, the `[RL]` server log prefix, "RL" in docstrings and in the server start-up banner. The firmware boot screen displays "Gant AVC" (AVC = stroke) and the simulator docstring describes a "post-stroke patient". Despite these names, layer 2 is a rule-based policy, not reinforcement learning (no learning, no Q-table, no value function), and the assessment logic is not stroke-specific.

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        GLOVE (ESP32)                        │
│  5× Velostat flex sensors (via CD74HC4067 mux, ch. C0–C4)   │
│  3× FSR pressure sensors (direct ADC: GPIO34/35/36)         │
│                                                             │
│  Layer 0: EMA filter (α = 0.2)                              │
│  State machine · rep counting · OLED / LED / buzzer / button│
│  HTTP (WiFi): GET /status · POST /evaluation · POST /data   │
└────────────────────────────┬────────────────────────────────┘
                             │  WiFi / HTTP JSON
┌────────────────────────────▼────────────────────────────────┐
│                  BRAIN (Raspberry Pi 5, Flask)              │
│                                                             │
│  Layer 1: Motor profile classification                      │
│           k-NN · 5 features · 4 profiles                    │
│  Layer 2: Adaptive difficulty policy (rule-based)           │
│           + Safety Envelope + exercise library              │
│  Layer 3: Amplitude trend prediction (linear regression)    │
│  Messages returned to the glove (coach text, adaptation     │
│  message, prediction) shown on the OLED (truncated)         │
└─────────────────────────────────────────────────────────────┘
```

### Pipeline — layer by layer

| Layer | Role | Method | Location |
|---|---|---|---|
| 0 — Signal filtering | Smooth sensor noise | EMA filter (α = 0.2) | ESP32 (C++) |
| 1 — Motor profile classification | Identify the motor profile from 5 features | k-NN (scikit-learn) | RPi (Python) |
| 2 — Adaptive difficulty | Adjust exercise level / switch exercise after each series | Rule-based policy · Safety Envelope · reward shaping (logged) | RPi (Python) |
| 3 — Progress prediction | Estimate amplitude trend over 2 weeks | Linear regression | RPi (Python) |

## 🔧 Hardware

| Component | Role |
|---|---|
| ESP32 DevKit | Sensor reading, EMA filtering, state machine, WiFi/HTTP |
| CD74HC4067 | 16-channel analog multiplexer (channels C0–C4 used for the 5 flex sensors) on one analog GPIO |
| 5× Velostat flex sensors (handmade) | Per-finger flexion, mapped linearly to a 0–90° scale (not a calibrated angle) |
| 3× FSR pressure sensors | Grip pressure — thumb, index, middle finger (ADC 0–3500 mapped to 0–100 %) |
| OLED SSD1306 128×64 (I²C, address 0x3C) | Instructions, feedback, messages |
| LED + buzzer + button | Multimodal feedback and single-button control |
| Raspberry Pi 5 | Flask server, k-NN, adaptive policy, regression |

### Wiring

```
CD74HC4067:
  SIG → GPIO39    S0 → GPIO33    S1 → GPIO32
  S2  → GPIO17    S3 → GPIO16    EN  → GND    VCC → 3.3V
  C0–C4 → Velostat flex sensors (fingers 1–5)
  (other channels not used)

FSR pressure sensors (direct ADC):
  Thumb → GPIO34    Index → GPIO35    Middle → GPIO36

Sensor conditioning: each flex sensor and each FSR forms a voltage
divider (sensor between 3.3V and the ADC node, 10 kΩ from the node to GND).

OLED SSD1306 (I2C):  SDA → GPIO21    SCL → GPIO22

Other:  LED → GPIO4 (1 kΩ series resistor)
        Buzzer → GPIO14 (switched ON/OFF with digitalWrite, no PWM tone)
        Button → GPIO18 (to GND, internal pull-up, active low)
```

Each multiplexer channel is read as the average of 8 ADC samples (12-bit, 11 dB attenuation), then EMA-filtered. Each FSR input is read with a single ADC sample per update, then EMA-filtered.

> ⚠️ `docs/schema_kicad.pdf` (rev v1.0, 2026-08-15) does not yet match this wiring: its net labels are attached to ESP32-WROOM-32D module pin numbers instead of GPIO numbers, and the multiplexer enable pin (Ē) is left unconnected. The wiring above, taken from the firmware, is the reference.

## 🎮 User interaction (firmware)

### Single button

| Action | Detection | Use |
|---|---|---|
| Long press | ≥ 1500 ms (detected on release) | Wake up (sleep screen) / return to sleep (prediction screen, last screen of a session) |
| Short press | < 1500 ms, not followed by a second short press released within 400 ms | Next / confirm (hardware screen, each assessment test, adaptation and coach screens); during an exercise: declare the series failed |
| Double press | two short presses; the second release occurs < 400 ms after the first release | Validate / start (welcome, hardware, profile and end-of-session screens) |

A short press is therefore reported with a ~400 ms delay (the firmware waits to rule out a double press).

### Feedback

- **LED:** on while the movement is detected as correct during an exercise, off otherwise; blinks at wake-up, on WiFi connection, on series success and at the end of the session; brief flash at the end of boot.
- **Buzzer:** one short beep per validated repetition (short beeps also confirm most button-triggered screen changes and the end of boot); a double beep when a series is successfully completed (not after a manual failure); 3 long beeps when the end-of-session screen is reached.

### State machine

sleep → welcome → (GET /status) → [hardware screen → evaluation (4 tests) → profile] → exercise → (series success screen, ~1.5 s, only if the target is reached) → adaptation → coach message → exercise … After the last series of the session the glove goes from the exercise directly to the end-of-session screen (the adaptation screen is only visible during the end-of-session beeps and the coach screen is skipped) → prediction → sleep.

### Repetition counting (on the ESP32)

A movement is considered correct when the mean flexion of the 5 fingers is > 45° and the mean absolute deviation of the fingers from that mean is < 25°. A repetition is counted about 1 s after the correct posture is first detected. The timer is not reset when the posture is lost (nor between series), and while the posture is held continuously one repetition is counted roughly every second; there is no requirement to reopen the hand between repetitions. A series is successful when the target number of repetitions is reached; a short press during an exercise declares a voluntary failure. The same criterion is applied to every exercise (see limitations).

### Series buffer

During an exercise the glove records 5 angles + 3 pressures every ~300 ms, up to 200 samples (≈ 60 s); later samples of a longer series are not recorded. The buffer is sent to the server at the end of the series.

### Offline

The firmware attempts the WiFi connection only at boot (10 s timeout); on failure it displays "WiFi echoue. / Mode hors-ligne." Every HTTP request is skipped while WiFi is not connected: the glove still goes through its screens with default values (assessment, 15 target repetitions, instruction "Suivez le mouvement"), but nothing is sent or saved, no profile is computed and the session never ends. There is no retry.

## 🤖 AI Pipeline — Technical Details

### Layer 0 — EMA filter (ESP32)

```
y[n] = α·x[n] + (1−α)·y[n−1],   α = 0.2
```

The filter is applied to the 5 flex channels and the 3 pressure channels at every main-loop iteration (plus one extra update each time an assessment sample is taken); the filters are initialised with a raw reading at boot. Flex readings are converted to angles by a linear map between per-finger `flexMin`/`flexMax` constants hard-coded in the firmware (and duplicated, with the pressure constants, in `couche1_knn.py`, where they are not used for computation). For all five fingers `flexMax` is 4094 (ADC full scale); `flexMin` values were measured on the prototype and differ per finger (699, 0, 2260, 15, 1426).

### Layer 1 — Motor profile classification (k-NN)

**Assessment protocol — 4 tests** (sampled every ~200 ms from the moment the test screen appears, at most 30 samples ≈ 6 s per test; instructions displayed on the OLED, in French; the patient moves to the next test with a short press):

| Test | Instruction | Used to compute |
|---|---|---|
| Test 1 | Close the hand slowly, 5× | Amplitude, speed |
| Test 2 | Hold the hand open, still, 10 s | Tremor proxy |
| Test 3 | Squeeze the ball hard, 5× (flex + FSR) | Force, speed, asymmetry |
| Test 4 | Repeat opening quickly, 20× | Asymmetry |

The tests are inspired by clinical assessments (Fugl-Meyer FMA-UE, ARAT, UPDRS tremor items); no clinical score is computed or reproduced.

**5 extracted features** (`ExtracteurMetriques`, scale 0–100):

| Feature | Computation |
|---|---|
| Amplitude | Mean over fingers of the maximum angle in Test 1, divided by 90° |
| Speed | Largest mean inter-sample angle change (across fingers) over Tests 1 and 3, normalised by 45° per sample interval, capped at 100 |
| Force | Mean FSR pressure (%) over the 3 sensors and all samples of Test 3 |
| Tremor (proxy) | Mean over fingers of the temporal variance of the angles in Test 2, normalised by 50 deg², capped at 100. This is a variance measure, not a spectral/FFT analysis (the sampling rate is too low for that) |
| Asymmetry | Standard deviation across fingers of the maximum angle, averaged over Tests 3 and 4, normalised by 45°, capped at 100 |

An empty test buffer is replaced by zeros.

**4 motor profiles (output classes):**

| Profile | Description | Exercises (in order) |
|---|---|---|
| `deficit_mobilite` | Reduced range of motion, low force and speed | E1, E2, E3, E7 |
| `deficit_controle` | High tremor proxy, moderate amplitude | E3, E8, E9, E4 |
| `deficit_coordination` | High inter-finger asymmetry | E2, E4, E5, E6 |
| `recuperation` | High amplitude/speed/force, low tremor and asymmetry | E6, E9, E10, E7 |

**Training data (simulated):** the model is trained at server start-up on a synthetic dataset (`generer_dataset`: 80 samples per class, i.e. 320 in total, fixed seed 42, Gaussian, clipped to 0–100). Means (σ) per feature [amplitude, speed, force, tremor, asymmetry]:

| Profile | amplitude | speed | force | tremor | asymmetry |
|---|---|---|---|---|---|
| mobilité | 18 (8) | 22 (7) | 14 (7) | 12 (5) | 20 (8) |
| contrôle | 55 (10) | 42 (15) | 50 (12) | 78 (10) | 30 (10) |
| coordination | 45 (12) | 38 (10) | 40 (10) | 18 (8) | 80 (8) |
| récupération | 83
