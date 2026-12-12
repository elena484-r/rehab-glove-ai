# Connected Rehabilitation Glove — Adaptive Hand Motor Rehabilitation

**Elena Reca** · ESIEA, 3rd-year engineering student (embedded systems track)

Solo personal project · June–September 2026 · Hardware, embedded firmware and AI pipeline

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Arduino](https://img.shields.io/badge/Arduino-00979D?logo=arduino&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

> **Research prototype.** This is not a medical device. It has not been tested on patients and has not been clinically validated. See [Known limitations and roadmap](#known-limitations-and-roadmap).

**Demo video:** [Google Drive](https://drive.google.com/drive/folders/1MXRa0P0_Y4X-zL7HEakiRdYdRw1uvEN8?usp=sharing)

## Summary

A low-cost connected glove that guides hand exercises and adapts their difficulty automatically. It:

- measures finger flexion (5 handmade Velostat flex sensors) and grip pressure (3 FSR) in real time;
- classifies the user's motor profile with a **k-NN classifier** (4 profiles) from a fixed 4-test assessment;
- adapts exercise difficulty between series with a **rule-based policy** (fixed rules, safety bounds, logged reward shaping);
- estimates the amplitude trend over the next 2 weeks with a **linear regression** on session history;
- guides the user with an OLED display, an LED, a buzzer and a single button.

Acquisition, filtering, repetition counting and the user interface run on an **ESP32**. Classification, adaptation and prediction run on a **Raspberry Pi 5** (Flask server). The two communicate over WiFi with HTTP/JSON.

**Key facts**

- **Scope:** solo project covering hardware design and assembly, firmware, server and AI pipeline.
- **Testing:** end-to-end tests on the prototype with the author as the user, and offline tests with a patient simulator. No tests on patients.
- **Training data:** synthetic, no patient data (see [Layer 1](#layer-1--motor-profile-classification-k-nn)).

## Table of contents

- [Motivation](#motivation)
- [System architecture](#system-architecture)
- [Hardware](#hardware)
- [Firmware and user interaction](#firmware-and-user-interaction)
- [Processing pipeline](#processing-pipeline)
- [Server API](#server-api)
- [Testing](#testing)
- [Repository structure](#repository-structure)
- [Setup and run](#setup-and-run)
- [Known limitations and roadmap](#known-limitations-and-roadmap)
- [References](#references)
- [Author and license](#author-and-license)

## Motivation

Hand motor impairment is common after a stroke, and also occurs in other neurological and orthopedic conditions. Motor recovery relies on intensive, repetitive, task-specific practice (Langhorne et al., 2009), which is difficult to sustain at home without structured feedback. This prototype explores a simple way to provide that structure: measure the movement, count repetitions and adjust the difficulty automatically.

The assessment features are generic biomechanical quantities (amplitude, speed, force, tremor proxy, asymmetry). No condition-specific logic is implemented.

## System architecture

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
│               SERVER (Raspberry Pi 5, Flask)                │
│                                                             │
│  Layer 1: Motor profile classification                      │
│           k-NN · 5 features · 4 profiles                    │
│  Layer 2: Adaptive difficulty policy (rule-based)           │
│           + Safety Envelope + exercise library              │
│  Layer 3: Amplitude trend prediction (linear regression)    │
│  Messages returned to the glove and shown on the OLED       │
└─────────────────────────────────────────────────────────────┘
```

| Layer | Role | Method | Runs on |
|---|---|---|---|
| 0 — Signal filtering | Smooth sensor noise | EMA filter (α = 0.2) | ESP32 (C++) |
| 1 — Motor profile classification | Identify the motor profile from 5 features | k-NN (scikit-learn) | Raspberry Pi 5 (Python) |
| 2 — Adaptive difficulty | Adjust the level or switch exercise after each series | Rule-based policy · Safety Envelope · reward shaping (logged) | Raspberry Pi 5 (Python) |
| 3 — Progress prediction | Estimate the amplitude trend over 2 weeks | Linear regression | Raspberry Pi 5 (Python) |

## Hardware

| Component | Role |
|---|---|
| ESP32 development board (ESP32-WROOM-32D module) | Sensor reading, EMA filtering, state machine, WiFi/HTTP |
| CD74HC4067 | 16-channel analog multiplexer; channels C0–C4 read the 5 flex sensors on one analog GPIO |
| 5× Velostat flex sensors (handmade) | Per-finger flexion, mapped linearly to a 0–90° scale (not a calibrated angle) |
| 3× FSR pressure sensors | Grip pressure on thumb, index and middle finger (ADC 0–3500 mapped to 0–100 %) |
| OLED SSD1306 128 × 64 (I²C, address 0x3C) | Instructions, feedback and messages |
| LED, buzzer, push button | Visual and audio feedback, single-button control |
| Raspberry Pi 5 | Flask server, k-NN, adaptive policy, regression |
| Soft ball | Used during assessment Test 3 (grip) |

### Wiring

```
CD74HC4067:
  SIG → GPIO39    S0 → GPIO33    S1 → GPIO32
  S2  → GPIO17    S3 → GPIO16    EN  → GND    VCC → 3.3V
  C0–C4 → Velostat flex sensors (fingers 1–5); other channels unused

FSR pressure sensors (direct ADC):
  Thumb → GPIO34    Index → GPIO35    Middle → GPIO36

Sensor conditioning: each flex sensor and each FSR forms a voltage divider
(sensor between 3.3V and the ADC node, 10 kΩ from the node to GND).

OLED SSD1306 (I²C):  SDA → GPIO21    SCL → GPIO22

Other:  LED    → GPIO4 (1 kΩ series resistor)
        Buzzer → GPIO14 (switched on/off with digitalWrite, no PWM tone)
        Button → GPIO18 (to GND, internal pull-up, active low)
```

Each multiplexer channel is read as the average of 8 ADC samples (12-bit, 11 dB attenuation), then EMA-filtered. Each FSR is read with one ADC sample per update, then EMA-filtered.

> **Schematic status.** `docs/schema_kicad.pdf` (rev v1.0, 2026-08-15) is not yet aligned with this wiring: its net labels are attached to ESP32-WROOM-32D module pin numbers instead of GPIO numbers, the multiplexer enable pin (E) is left unconnected, and the OLED symbol (ER_OLEDM0.91) should be checked against the 128 × 64 SSD1306 configured in the firmware. The wiring above, taken from the firmware, is the reference.

## Firmware and user interaction

The firmware (`esp32/gant_esp32_v2.ino`) is a state machine driven by one button. On-device text and code identifiers are in French.

**State machine:** sleep → welcome → (`GET /status`) → [equipment screen → assessment (4 tests) → profile] → exercise → series success screen (≈ 1.5 s, only if the target is reached) → adaptation → coach message → exercise … → end of session → prediction → sleep. The part in brackets only runs when the server requests an assessment.

**Repetition counting (ESP32):** the posture is considered correct when the mean flexion of the 5 fingers is above 45° and the mean absolute deviation of the fingers from that mean is below 25°. A repetition is counted about 1 s after the correct posture is first detected. A series succeeds when the target number of repetitions is reached; a short press during an exercise declares the series failed. The same criterion is used for every exercise (see [limitations](#known-limitations-and-roadmap)).

**Data buffers:** during the assessment, each test is sampled every ≈ 200 ms (up to 30 samples, ≈ 6 s). During an exercise, the glove records 5 angles + 3 pressures every ≈ 300 ms (up to 200 samples, ≈ 60 s) and sends the buffer to the server at the end of the series.

<details>
<summary><b>Button, LED and buzzer details</b></summary>

| Action | Detection | Use |
|---|---|---|
| Long press | ≥ 1500 ms (detected on release) | Wake up (sleep screen); back to sleep (prediction screen) |
| Short press | < 1500 ms, not followed by a second short press released within 400 ms | Next / confirm (equipment screen, each assessment test, adaptation and coach screens); during an exercise: declare the series failed |
| Double press | Two short presses, the second released < 400 ms after the first | Validate / start (welcome, equipment, profile and end-of-session screens) |

A short press is reported with a delay of about 400 ms, because the firmware waits to rule out a double press.

- **LED:** on while the posture is correct during an exercise, off otherwise; blinks at wake-up, on WiFi connection, on series success and at the end of the session; brief flash at the end of boot.
- **Buzzer:** one short beep per validated repetition (short beeps also confirm most screen changes and the end of boot); a double beep when a series is completed successfully; 3 long beeps at the end of the session.

</details>

<details>
<summary><b>Firmware edge cases</b></summary>

- **Repetition timer:** the 1 s timer is not reset when the posture is lost (nor between series). While the posture is held continuously, one repetition is counted roughly every second; reopening the hand between repetitions is not required.
- **End of session:** after the last series, the glove goes from the exercise directly to the end-of-session screen. The adaptation screen is only visible during the end-of-session beeps, and the coach screen is skipped.
- **Offline mode:** the WiFi connection is attempted only at boot (10 s timeout). On failure, the glove displays "WiFi echoue. / Mode hors-ligne." and skips every HTTP request: it still goes through its screens with default values (assessment, 15 target repetitions, instruction "Suivez le mouvement"), but nothing is sent or saved, no profile is computed and the session never ends. There is no retry.
- **Message display:** after each series, the server returns `message_rl` (the adaptation decision, e.g. "Maintien niveau 2") and `coach` ("Serie N: " followed by the same decision), shown on the adaptation screen (2 lines) and the coach screen (3 lines) of 21 characters. Longer messages are cut: after an exercise change, the name of the new exercise is not visible on the adaptation screen, and at most its first word is visible on the coach screen.

</details>

## Processing pipeline

### Layer 0 — EMA filter (ESP32)

```
y[n] = α·x[n] + (1 − α)·y[n−1],   α = 0.2
```

The filter is applied to the 5 flex channels and the 3 pressure channels at every main-loop iteration (plus one extra update each time an assessment sample is taken). The filters are initialized with a raw reading at boot. Flex readings are converted to angles by a linear map between per-finger `flexMin`/`flexMax` constants hard-coded in the firmware: `flexMax` is 4094 (ADC full scale) for all fingers, and the `flexMin` values were measured on the prototype (699, 0, 2260, 15, 1426). These constants are duplicated in `couche1_knn.py` for reference only.

### Layer 1 — Motor profile classification (k-NN)

**Assessment protocol** (instructions displayed on the OLED in French; the user moves to the next test with a short press):

| Test | Instruction | Used to compute |
|---|---|---|
| Test 1 | Close the hand slowly, 5× | Amplitude, speed |
| Test 2 | Hold the hand open and still, 10 s | Tremor proxy |
| Test 3 | Squeeze the ball hard, 5× (flex + FSR) | Force, speed, asymmetry |
| Test 4 | Open the hand quickly, 20× | Asymmetry |

The tests are inspired by clinical assessments (Fugl-Meyer upper extremity, ARAT, UPDRS tremor items). No clinical score is computed or reproduced.

**Features** (`ExtracteurMetriques`, scale 0–100):

| Feature | Computation |
|---|---|
| Amplitude | Mean over fingers of the maximum angle in Test 1, divided by 90° |
| Speed | Largest mean inter-sample angle change (across fingers) over Tests 1 and 3, normalized by 45° per sample interval, capped at 100 |
| Force | Mean FSR pressure (%) over the 3 sensors and all samples of Test 3 |
| Tremor (proxy) | Mean over fingers of the temporal variance of the angles in Test 2, normalized by 50 deg², capped at 100. A variance measure, not a spectral analysis (the sampling rate is too low) |
| Asymmetry | Standard deviation across fingers of the maximum angle, averaged over Tests 3 and 4, normalized by 45°, capped at 100 |

An empty test buffer is replaced by zeros.

**Motor profiles (output classes) and assigned exercises:**

| Profile | Description | Exercises (in order) |
|---|---|---|
| `deficit_mobilite` | Reduced range of motion, low force and speed | E1, E2, E3, E7 |
| `deficit_controle` | High tremor proxy, moderate amplitude | E3, E8, E9, E4 |
| `deficit_coordination` | High inter-finger asymmetry | E2, E4, E5, E6 |
| `recuperation` | High amplitude, speed and force; low tremor and asymmetry | E6, E9, E10, E7 |

**Training data (synthetic).** The model is trained at server start-up on a synthetic dataset (`generer_dataset`): 80 samples per class (320 in total), Gaussian, clipped to 0–100, fixed seed 42. Mean (standard deviation) per feature:

| Profile | Amplitude | Speed | Force | Tremor | Asymmetry |
|---|---|---|---|---|---|
| `deficit_mobilite` | 18 (8) | 22 (7) | 14 (7) | 12 (5) | 20 (8) |
| `deficit_controle` | 55 (10) | 42 (15) | 50 (12) | 78 (10) | 30 (10) |
| `deficit_coordination` | 45 (12) | 38 (10) | 40 (10) | 18 (8) | 80 (8) |
| `recuperation` | 83 (7) | 76 (8) | 79 (8) | 10 (5) | 14 (6) |

**Classifier.** `StandardScaler` + `KNeighborsClassifier` (k = 5, Euclidean distance). At inference, the 20 nearest neighbors are combined with inverse-distance weighting to give a percentage per profile; the highest percentage gives the dominant profile and is logged as the confidence. The k = 5 majority vote itself is not used at inference.

**Result.** 5-fold cross-validation accuracy: **100.0 % ± 0.0 %**. This figure only shows that the four synthetic classes are well separated; it says nothing about performance on real users. In addition, the scaler is fitted on the whole dataset before cross-validation.

`modele_knn.json` is a serialized copy of the scaler parameters and standardized training data, written by `couche1_knn.py`. The server does not load it; it retrains the model at start-up.

### Exercise library (`exercises.py`)

10 exercises × 5 difficulty levels. Each level defines a target number of repetitions and the instruction shown on the OLED. Each exercise has reward weights (amplitude, force, speed, tremor, asymmetry) that sum to 1.

| ID | Exercise | Main metric | Repetitions, levels 1→5 | Weights (amp, force, speed, tremor, asym) |
|---|---|---|---|---|
| E1 | Ouverture/Fermeture | amplitude | 10, 15, 20, 30, 40 | .5 .1 .2 .1 .1 |
| E2 | Flexion par doigt | asymmetry | 5, 10, 15, 20, 25 | .2 .1 .1 .2 .4 |
| E3 | Flexion controlee | tremor | 5, 8, 10, 12, 15 | .3 .1 .1 .4 .1 |
| E4 | Opposition Pouce-Index | force | 8, 12, 15, 20, 25 | .2 .4 .1 .2 .1 |
| E5 | Sequence pouce-doigts | asymmetry | 5, 8, 10, 15, 20 | .1 .1 .2 .2 .4 |
| E6 | Sequence digitale | asymmetry | 5, 8, 12, 15, 20 | .2 .1 .2 .1 .4 |
| E7 | Pression progressive | force | 8, 10, 12, 15, 20 | .2 .5 .1 .1 .1 |
| E8 | Maintien isometrique | tremor | 5, 6, 8, 10, 12 | .1 .3 0 .5 .1 |
| E9 | Cible angulaire | tremor | 5, 6, 8, 10, 12 | .3 .1 .1 .4 .1 |
| E10 | Tache fonctionnelle | force | 5, 8, 10, 12, 15 | .2 .3 .1 .2 .2 |

At runtime, the server uses the target repetitions, the OLED instruction, the exercise name and the reward weights. Success thresholds and main metrics are used by the offline simulator only. Hold durations, speed labels, descriptions, `profils_cibles` and the per-exercise `MAX_SERIES` attribute are informational (the series cap actually applied is `MAX_SERIES = 5` in `couche2_rl_env.py`).

### Layer 2 — Adaptive difficulty policy (rule-based)

After each series, a fixed set of rules decides how to change the difficulty. Nothing is learned: there is no Q-table, value function or training. The decision depends only on the outcome of the series (target reached or not), the recent history and counters.

**Patient state** (saved in `progress_patient.json` after each assessment, each new session and each series): profile, exercise list and index, difficulty level [1–5], session number, last 3 series results, number of series on the current exercise, consecutive successes at level 5, fatigue index [0–1] (+0.04 per series, reset on exercise change and at each new session).

**Actions**, evaluated in this order:

| Action | Effect | Condition |
|---|---|---|
| A3 — Next exercise | Next exercise, level reset to 1, counters and fatigue reset (end of session after the last exercise) | 3 consecutive successes at level 5, or 5 series done on the current exercise |
| A1 — Increase | Level + 1 (max 5), history reset | Last 3 series successful |
| A2 — Decrease | Level − 1 (min 1), history reset | Last 2 series failed, or fatigue > 0.7 with a failed series |
| A0 — Maintain | Level unchanged | Otherwise |

**Safety Envelope:** the difficulty is always clamped to [1, 5], and an exercise is left after at most 5 series.

**Reward shaping** (computed and logged, not used for decisions):

```
R = w_amp·amplitude + w_force·force + w_speed·speed
    + w_tremor·(1 − tremor) + w_asym·(1 − asymmetry)
    − 0.2·[series failed] − 0.15·[fatigue > 0.7]
```

The weights are those of the current exercise. The metrics are computed by the server from the series buffer with the same definitions as in layer 1, applied to one continuous buffer and scaled to [0, 1].

**Session structure.** A session runs through the 4 exercises of the profile, and each series is one attempt at the target repetitions of the current level (5 to 40 depending on exercise and level). With the current constants, every exercise is left after exactly 5 series, so a complete session is always 20 series, and the highest reachable level is 3 (see [limitations](#known-limitations-and-roadmap)).

### Session management

| Session | Behavior |
|---|---|
| 1 | Mandatory k-NN assessment (4 tests) |
| 2–4, 6–9, … | No assessment. The patient state is kept by the server (reloaded from `progress_patient.json` after a server restart). The session restarts from the first exercise of the profile at the level reached on the last exercise of the previous session; series counters, history and fatigue are reset |
| 5, 10, 15, … | New k-NN assessment; a new patient state is created (level reset to 1) |

<details>
<summary><b>Session management edge cases</b></summary>

- A new session starts when the glove calls `GET /status` after the previous session has ended. If the glove is switched off mid-session, the next `GET /status` resumes the current exercise with the saved state (no new session, no new assessment).
- The "session ended" flag is cleared as soon as `GET /status` answers. If the assessment of session 5, 10, … is interrupted before `POST /evaluation` is received, the next `GET /status` resumes the saved state of the previous session (same session number, last exercise) without assessment; the next series then ends that session again and adds a second history entry for it. For session 1 (no saved state), the assessment is simply requested again.
- The per-session amplitude list used for the prediction is held in server memory and is lost if the server restarts mid-session.

</details>

### Layer 3 — Progress prediction (linear regression)

At the end of each session, the mean amplitude of its series (for each series: mean over the 5 fingers of each finger's maximum angle, in degrees; 0 if no series buffer was received during the session) is appended to `historique_patient.json`. The message returned at the end of the session is built as follows:

- before session 4, or with fewer than 2 history points: a generic message without a numerical estimate;
- if the history spans less than 0.5 day: the last mean amplitude only, with a recommendation to continue daily sessions;
- otherwise: a linear regression of amplitude versus time (days) is fitted on the whole history and evaluated 14 days after the last point. The prediction is clamped to 0–90°, and its difference with the last measured amplitude is limited to ±20°. The message (in French) reports a positive trend (≥ +1°), a trend to monitor (≤ −1°) or a stable amplitude; the first two advise checking with a physiotherapist.

The prediction screen holds 3 lines of 21 characters, so every prediction message is only partly visible on the glove; the full text is in the HTTP response.

## Server API

`rpi/pipeline_bridge.py`, port 5000. Single patient, single glove.

| Route | Sent by the glove | Main response fields |
|---|---|---|
| `GET /status` | — | `evaluation_requise`, `seance`, `materiel_requis`; if no assessment is required: current exercise (`exercice_id`, `consigne_oled`, `repetitions`, `difficulte`, `profil`, `exercice_position`, `exercice_total`) |
| `POST /evaluation` | `test1_angles`, `test2_angles`, `test3_angles`, `test3_pression`, `test4_angles` | `profil`, `profil_fr`, current exercise fields |
| `POST /data` | `serie_angles`, `serie_pression`, `succes`, `echec_manuel` (plus `angles` and `pressure_pct` snapshots, ignored by the server) | During a session: `fin_seance` (false), `coach`, `message_rl`, current exercise fields. At the end of a session: `fin_seance` (true), `coach`, `message_rl`, `prediction` |

`exercice_id` is returned for logging and is not used by the firmware. `POST /data` returns HTTP 400 if the server has no patient state (no assessment since start-up and no saved `progress_patient.json`).

## Testing

| What | How | Result |
|---|---|---|
| Full system (glove + server) | End-to-end sessions run on the prototype, with the author as the user (example of session history: `rpi/historique_patient_exemple.json`) | Complete sessions on the hardware: assessment, exercises, adaptation, end of session and prediction |
| Layer 1 | `python3 couche1_knn.py` | 5-fold CV accuracy 100.0 % ± 0.0 % on the synthetic dataset; the 4 test cases are classified as expected |
| Layer 2 | `python3 couche2_rl_env.py` | 8 simulated series; the exercise changes after the 5th series, as specified |
| Exercise library and simulator | `python3 exercises.py`, `python3 patient_sim.py` | Library listed per profile; 3 simulated sessions |

No test was carried out with patients, and the classifier has only seen synthetic data.

## Repository structure

```
rehab-glove-ai/
├── esp32/
│   └── gant_esp32_v2.ino          # Firmware: EMA, state machine, rep counting, HTTP
├── ia/                            # Offline copies (run without hardware)
│   ├── couche1_knn.py             # Layer 1: feature extraction + k-NN classifier
│   ├── couche2_rl_env.py          # Layer 2: adaptive policy + session manager
│   ├── exercises.py               # Exercise library (10 exercises × 5 levels)
│   ├── patient_sim.py             # Synthetic patient simulator (offline tests)
│   └── modele_knn.json            # Serialized k-NN scaler and training data
├── rpi/                           # Files deployed on the Raspberry Pi 5
│   ├── pipeline_bridge.py         # Flask server + layer 3 (prediction)
│   ├── couche1_knn.py             # Same as ia/
│   ├── couche2_rl_env.py          # Same as ia/
│   ├── exercises.py               # Same as ia/
│   ├── modele_knn.json            # Same as ia/
│   └── historique_patient_exemple.json   # Example session history
├── docs/
│   └── schema_kicad.pdf           # KiCad schematic (rev v1.0, see Schematic status)
├── .gitignore
├── LICENSE
└── README.md
```

The server imports the modules located next to it (`rpi/`). The `ia/` and `rpi/` copies are kept identical by hand.

Files created at runtime in the server's working directory (not versioned): `progress_patient.json`, `historique_patient.json`, `session_state.json`.

**Naming note.** Some names come from an earlier design iteration: `couche2_rl_env.py`, the class `AgentRL`, the field `message_rl`, the `[RL]` log prefix and "RL" in the server start-up banner. Layer 2 is a rule-based policy, not reinforcement learning. The firmware boot screen displays "Gant AVC" (AVC = stroke), although the assessment logic is not stroke-specific. *Couche* means *layer*.

## Setup and run

### ESP32

1. Open `esp32/gant_esp32_v2.ino` in Arduino IDE 2.x with the ESP32 board package installed.
2. Install **ArduinoJson 7.x**, Adafruit SSD1306 and Adafruit GFX. The sketch uses ArduinoJson 6-style declarations (`StaticJsonDocument`, `DynamicJsonDocument`, `createNestedArray`, `containsKey`), which ArduinoJson 7 accepts as deprecated aliases (compile warnings). Do not use ArduinoJson 6.x (see limitations).
3. Set `WIFI_SSID`, `WIFI_PASSWORD` and `SERVER_BASE` (e.g. `http://<RPi-IP>:5000`) in the network configuration block. Never commit real credentials.
4. Flash the ESP32.

### Raspberry Pi 5

```bash
git clone https://github.com/elena484-r/rehab-glove-ai
cd rehab-glove-ai/rpi
pip install flask numpy scikit-learn --break-system-packages
python3 pipeline_bridge.py    # trains the k-NN, then starts Flask on port 5000
```

The server listens on all interfaces (`0.0.0.0`) in Flask debug mode (interactive debugger enabled, auto-reloader disabled), without authentication or encryption. Use it only on a trusted local network.

### Offline tests (no hardware)

```bash
cd rehab-glove-ai/ia
python3 couche1_knn.py     # trains the k-NN, prints the CV accuracy, writes modele_knn.json, tests 4 cases
python3 couche2_rl_env.py  # simulates 8 series with the adaptive policy (deficit_mobilite, starting at level 2)
python3 patient_sim.py     # simulates 3 sessions (one try per exercise at level 2) for deficit_mobilite
python3 exercises.py       # lists the exercise library per profile
```

## Known limitations and roadmap

| Limitation | Details and next step |
|---|---|
| No clinical validation | No test on patients; the classifier is trained on synthetic Gaussian data. Validation on real users with a physiotherapist or neurologist would be required before any clinical use |
| Handmade Velostat sensors | Non-linear; per-finger `flexMin`/`flexMax` constants are hard-coded and there is no calibration at start-up. Next step: commercial flex sensors (e.g. Spectra Symbol) and a calibration routine |
| Tremor is a variance proxy | Sampling every 200–300 ms (≈ 3–5 Hz) gives a Nyquist limit of ≈ 1.7–2.5 Hz, too low for spectral tremor analysis (parkinsonian rest tremor is typically 4–6 Hz) |
| Generic repetition criterion | The same posture criterion is used for all exercises; exercise-specific validation (single finger, hold duration, target angle) is not implemented. The 1 s timer is not reset when the posture is lost, and a posture held continuously is counted about once per second |
| Levels 4–5 not reachable | Three consecutive successes are needed to go up one level and an exercise is left after 5 series, so the level rises at most once per exercise. Each new exercise restarts at level 1, so only the first exercise of a session (which inherits a level of at most 2) can reach level 3, and the "3 successes at level 5" rule never triggers. Next step: fewer successes required or a higher series cap |
| Fatigue rule inactive | Fatigue grows by 0.04 per series and is reset at each exercise change (max 5 series), so it never exceeds 0.2: the "fatigue > 0.7" rule and the 0.15 reward penalty never trigger |
| Reward logged only | Decisions are rule-based; the reward is not used for learning |
| Fixed assessment buffers | 30 samples (≈ 6 s) per test, whereas the instructions mention a 10 s hold (Test 2) and 20 repetitions (Test 4); later samples are ignored. Series buffers are capped at 200 samples (≈ 60 s) |
| ArduinoJson version | The outgoing JSON payloads only fit because ArduinoJson 7 ignores the fixed capacities written in the sketch (`StaticJsonDocument<2048>`, `DynamicJsonDocument(24576)`). With ArduinoJson 6, the assessment payload overflows (the server answers HTTP 500) and series longer than 152 samples (≈ 46 s) lose their `succes`/`echec_manuel` fields. Next step: migrate to the ArduinoJson 7 `JsonDocument` API |
| OLED text truncation | Text areas hold 2–3 lines of 21 characters, so prediction messages, exercise-change messages and the end-of-session adaptation message are cut. The series success screen displays "2x appui = suite" although it moves on automatically. Next step: shorter messages or scrolling |
| Schematic not aligned | See [Schematic status](#wiring) |
| Network robustness | No retry: if an HTTP request fails, the series buffer is cleared and the data of that series are lost |
| Single patient, no security | One patient and one glove per server, no authentication, plain HTTP, Flask debug mode enabled |
| Safety features | No pain questionnaire and no emergency stop (future work) |
| Regulatory | Any medical use would require a conformity assessment under the Medical Device Regulation (EU) 2017/745 |

## References

- Langhorne P., Coupar F., Pollock A. (2009). Motor recovery after stroke: a systematic review. *The Lancet Neurology*, 8(8), 741–754.
- Fugl-Meyer A.R. et al. (1975). The post-stroke hemiplegic patient. 1. A method for evaluation of physical performance. *Scandinavian Journal of Rehabilitation Medicine*, 7(1), 13–31.
- Lyle R.C. (1981). A performance test for assessment of upper limb function in physical rehabilitation treatment and research. *International Journal of Rehabilitation Research*, 4(4), 483–492 (ARAT).
- Goetz C.G. et al. (2008). Movement Disorder Society-sponsored revision of the Unified Parkinson's Disease Rating Scale (MDS-UPDRS): scale presentation and clinimetric testing results. *Movement Disorders*, 23(15), 2129–2170.

These scales inspired the design of the assessment; they are not implemented as scoring systems.

## Author and license

**Elena Reca** — ESIEA, 3rd-year engineering student (embedded systems track), looking for a work-study position (alternance) in medical devices, medical robotics or embedded AI from September 2027.

I designed and built the hardware and the overall system on my own. The software was developed with the help of AI coding tools; I reviewed, integrated and tested all of it on the prototype.

**License:** all rights reserved — see [`LICENSE`](LICENSE).



