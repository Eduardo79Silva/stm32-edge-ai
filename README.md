# STM32 Edge AI

**TinyML and six-axis motion sensing on an STM32L476RG (Nucleo-64).**

This project explores the path from inertial-sensor data to a small gesture classifier on a resource-constrained microcontroller. The repository currently contains two related workstreams: STM32 firmware for IMU acquisition and filtering, and a Python pipeline for training and exporting a quantized 1D CNN. They are not yet connected into a complete on-device inference application.

**Status:** Active development. Sensor reads and CMSIS-DSP filtering are present; deterministic sampling and firmware-side model inference remain unfinished.

## At a glance

| Area              | Current implementation                                                |
| ----------------- | --------------------------------------------------------------------- |
| MCU               | STM32L476RG, ARM Cortex-M4                                            |
| Development board | STM32 Nucleo-64                                                       |
| Sensor            | MPU-6050, accelerometer and gyroscope over I²C                        |
| Firmware          | C++17, STM32 HAL, CMSIS-DSP                                           |
| Host-side ML      | Python, TensorFlow/Keras, NumPy, SciPy, scikit-learn                  |
| Model             | 1D CNN for four gesture classes; full-integer int8 TFLite export path |
| Firmware output   | UART2 diagnostics at 115200 baud                                      |

## What is implemented

### Firmware

The tracked application in `firmware/Core/Src/main.cpp` currently:

- Initializes the STM32 HAL, I²C1, UART2, and the TIM2 peripheral.
- Reads the MPU-6050 identity register and configures the sensor's power, sample-rate divider, and digital low-pass filter registers.
- Reads the three accelerometer and three gyroscope axes over I²C.
- Converts accelerometer readings to _g_ and gyroscope readings to degrees per second using the configured sensor sensitivities.
- Applies CMSIS-DSP floating-point biquad cascade filters to all six channels.
- Prints the filtered measurements and HAL transfer status over UART.

The firmware sets the MPU-6050 sample-rate divider to `4` and configures its digital low-pass filter. This is a nominal 200 Hz sensor configuration; it is not evidence of a deterministic 200 Hz application sampling loop.

### Host-side gesture model

`ml/hgag.py` provides a training and export pipeline for the HGAG-DATA1 gesture dataset:

- Loads six-axis accelerometer/gyroscope windows containing 250 samples per gesture repetition.
- Maps four labels: `Clapping`, `Fist Making`, `Thumb Up`, and `Wrist Flexion`.
- Builds a 1D CNN with two convolutional stages, max pooling, global average pooling, and a softmax classifier.
- Splits samples into training, validation, and test partitions.
- Converts the trained model to full-integer int8 TensorFlow Lite and evaluates the quantized model on the host test partition.
- Exports a C header and prints CMSIS-DSP Butterworth band-pass coefficients for the configured 30–90 Hz band.

The generated model and dataset are local artifacts; they are not committed to this repository.

## Known gaps and reproducibility notes

These are important limits of the current checkout, not completed features:

- The firmware loop uses blocking I²C reads, blocking UART output, and `HAL_Delay(5)`. It does not currently use a timer interrupt, DMA, or a buffered acquisition pipeline to guarantee deterministic sampling. TIM2 is configured but is not started in the current application flow.
- `main.cpp` includes TensorFlow Lite Micro and `hgag_classifier.h`, but the current source does not construct an interpreter, invoke the model, or produce gesture predictions.
- The generated `models/` directory is ignored by Git. The firmware CMake configuration also references `firmware/lib/libtensorflow-microlite.a`, which is not tracked in the repository. A clean checkout therefore does not contain all artifacts needed for a reproducible firmware link.
- The Python split is a random stratified sample split, not a subject-independent split. Its test score should not be interpreted as evidence of generalization to unseen users.
- The repository does not currently publish reproducible on-device inference latency, RAM/Flash use, power consumption, or validated end-to-end classification results.

## Host-side model workflow

### Requirements

Use a Python environment compatible with the installed TensorFlow release. The training script imports NumPy, SciPy, TensorFlow/Keras, scikit-learn, and Matplotlib.

```bash
cd ml
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scipy tensorflow scikit-learn matplotlib
```

Place the dataset at the path expected by the script:

```text
ml/datasets/HGAG-DATA/HGAG-DATA1/
```

Then run:

```bash
python hgag.py
```

The script writes generated model assets to the repository-level `models/` directory. Keep the dataset and generated binaries out of version control unless a deliberate artifact-management policy is added.

## Hardware and firmware dependencies

- [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) / STM32Cube HAL
- [ARM CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP) (configured as a submodule)
- [TensorFlow Lite for Microcontrollers](https://github.com/tensorflow/tflite-micro) (source submodule)
- STM32 Nucleo-64 with STM32L476RG
- MPU-6050 six-axis IMU

The firmware CMake project is present, but the missing prebuilt TensorFlow Lite Micro library and generated model header need to be supplied and the dependency paths reconciled before a clean-checkout build can be claimed. The repository does not currently provide a verified, end-to-end firmware build procedure.

## Next engineering milestones

1. Extract the MPU-6050 register handling into a small driver with explicit error handling and unit tests where possible.
2. Replace blocking loop timing with timer-driven acquisition and a bounded sample buffer; measure sample jitter and dropped samples.
3. Integrate the generated int8 model into TensorFlow Lite Micro and implement preprocessing, quantization, inference, and class decoding on the MCU.
4. Measure inference latency, peak RAM, Flash footprint, and power under a documented test setup.
5. Re-evaluate the model with subject-independent splits and publish the dataset protocol, class balance, confusion matrix, and quantized-model metrics.

## References

- [TensorFlow Lite for Microcontrollers](https://www.tensorflow.org/lite/microcontrollers)
- [ARM CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP)
- [STM32L476RG](https://www.st.com/en/microcontrollers-microprocessors/stm32l476rg.html)
- [STM32 Nucleo-64 user manual (UM1724)](https://www.st.com/resource/en/user_manual/um1724-stm32nucleo64-boards-mb1136-stmicroelectronics.pdf)

## License

MIT
