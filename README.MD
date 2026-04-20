# EMG-Controlled Poppy Ergo Jr Robot 

## Overview

This project demonstrates real-time control of a **Poppy Ergo Jr robot** using **EMG (Electromyography) signals**. Muscle activity is captured via a BrainFlow-compatible board (e.g., Ganglion), processed through a digital signal processing (DSP) pipeline, and translated into robot movements.

The system allows you to control robot directions (up, down, left, right) by flexing different muscles.

---

## Features

*  Real-time EMG signal acquisition
*  Digital signal processing pipeline:

  * High-pass filtering (removes DC offset)
  * Notch filtering (removes powerline noise)
  * Bandpass filtering (isolates muscle activity)
  * Rectification
  * Low-pass filtering (extracts envelope)
*  RMS-based muscle strength estimation
*  Real-time robot control
*  Simple threshold-based decision system

---

## Hardware Requirements

* EMG acquisition board (e.g., Ganglion)
* Poppy Ergo Jr robot
* EMG electrodes
* Computer with Python environment

---

## Software Dependencies

Install required Python libraries:

```bash
pip install numpy scipy brainflow pypot
```

---

## How It Works

### 1. Signal Acquisition

* Data is streamed from the EMG board at **200 Hz**
* Latest 256 samples are continuously read from the buffer

---

### 2. Signal Processing Pipeline

Each EMG channel is processed as follows:

1. **High-pass filter (10 Hz)**
   Removes DC offset and motion artifacts

2. **Notch filter (50 Hz)**
   Eliminates powerline interference

3. **Bandpass filter (20–80 Hz)**
   Isolates muscle activity frequencies

4. **Rectification**
   Converts signal to absolute values

5. **Low-pass filter (5 Hz)**
   Extracts smooth EMG envelope

---

### 3. Feature Extraction

Muscle strength is computed using **RMS (Root Mean Square):**

```python
current_strength = np.sqrt(np.mean(envelope[-50:]**2))
```

This provides a stable estimate of muscle activation.

---

### 4. Control Logic

Each EMG channel controls a direction:

| Channel | Action     |
| ------- | ---------- |
| CH1     | Move Up    |
| CH2     | Move Down  |
| CH3     | Move Left  |
| CH4     | Move Right |

If no channel exceeds the threshold, the robot returns to neutral position.

---

## Usage

### 1. Connect Hardware

* Attach EMG electrodes
* Connect EMG board
* Connect Poppy robot

---

### 2. Set Serial Port

Update the port in code:

```python
params.serial_port = "/dev/ttyACM0"
```

For Windows, this will look like:

```python
params.serial_port = "COM3"
```

---

### 3. Run the Script

```bash
python main.py
```

---

### 4. Control the Robot

* Flex different muscles to trigger movements
* Observe real-time EMG values in terminal

---

## Important Notes

###  Threshold Calibration

The current threshold is hardcoded:

```python
if strengths[0] > 100:
```

This is **not universal**. For better performance:

* Record resting signal
* Record maximum contraction
* Normalize values per user

---

###  Blocking Delays

Movement functions use `time.sleep()`, which may:

* Reduce responsiveness
* Introduce latency

For advanced use, consider non-blocking control.

---

## Project Structure

```
.
├── main.py        # Main script
└── README.md      # Documentation
```

---

## Possible Improvements

* ✅ User-specific calibration (MVC normalization)
* ✅ Machine learning classification (SVM, KNN)
* ✅ Multi-gesture recognition
* ✅ Smoother motion control (interpolation)
* ✅ Real-time visualization (plots)
* ✅ Stateful filtering (better signal continuity)

---

## Troubleshooting

### No Data from Board

* Check correct serial port
* Ensure board drivers are installed

### No Movement

* Verify EMG signal quality
* Adjust threshold value

### Noisy Signal

* Check electrode placement
* Ensure proper grounding
* Confirm 50 Hz notch filtering

---

## Acknowledgments

* BrainFlow for EMG data acquisition
* Poppy Project for robot platform
* SciPy for DSP tools

---

## Summary

This project bridges **biosignals and robotics**, showing how human muscle activity can directly control a physical system in real time. It serves as a strong foundation for more advanced human-machine interaction systems.
