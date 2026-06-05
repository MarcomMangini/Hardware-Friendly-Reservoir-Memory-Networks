# Hardware-Friendly Reservoir Memory Networks (HFRMN)

This repository contains the implementation of **Hardware-Friendly Reservoir Memory Networks (HFRMN)**. 

The project focuses on developing an Hardware-Friendly version of an advanced Reservoir Computing (RC) architecture known as the **Reservoir Memory Network (RMN)**. While standard Echo State Networks (ESNs) rely purely on recurrent dynamics for short-term memory, RMNs introduce explicit memory structures. This framework adapts and optimizes RMNs for efficient deployment on hardware accelerators and resource-constrained edge devices by implementing quantization, hardware-level clipping, and customized activation functions (such as the Mackey-Glass activation).

---

##  Repository Structure

The core logic of the project is organized into three main Python modules:

* **`reservoir.py`**: Contains the baseline models for standard Reservoir Computing. It includes conventional Echo State Network (ESN) implementations with leaky integrator neurons, circular law weight initialization, and the mathematical framework for standard reservoir states.
* **`reservoir_HF.py`**: The core of the "Hardware-Friendly" approach. This file implements adapted reservoir cells designed for physical hardware limits. It includes specific, resource-constrained activation functions (such as quantized and clipped Mackey-Glass) and tailored state mappings to optimize memory and computational footprint.
* **`experiments.py`**: The evaluation and benchmarking pipeline. This script handles dataset loading (e.g., MNIST, Fashion-MNIST, and time-series data via `aeon`), model selection, hyperparameter tuning, and performance tracking. It also integrates `codecarbon` to monitor environmental efficiency, comparing HFRMNs directly against standard GRU architectures.

---

##  Key Features

* **Hardware Constraints Simulation**: Emulates hardware clipping and quantization directly during software training and testing.
* **Custom Activations**: Features a specialized implementation of the Mackey-Glass activation function optimized for hardware input ranges.
* **Efficient Readout**: Utilizes Ridge Regression (`RidgeClassifierCV`) for fast, robust, and mathematically sound readout training without heavy backpropagation.
* **Sustainability Tracking**: Integrated with `codecarbon` to measure the computational energy footprint during benchmarks.

---

##  Prerequisites & Dependencies

To run the experiments, make sure you have the following libraries installed:

```bash
pip install tensorflow numpy scikit-learn tqdm aeon codecarbon os pickle time re
