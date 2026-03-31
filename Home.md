# Inverse Source EM — Project Wiki

Welcome to the official documentation wiki for **inverse-source-em**, a scientific machine learning framework for solving inverse electromagnetic source localization problems in cylindrical geometries.

This wiki provides:
- installation and quickstart instructions,
- user guides for all pipelines (surrogate, classification, regression),
- developer documentation and architectural notes,
- theoretical background (short thesis-style summary),
- API-level descriptions and examples.

---

## 📘 Overview

**inverse-source-em** is a modular research framework that integrates:

- **Surrogate EM forward models** (canonical & frozen baseline)
- **Source-count classification** (1–5 sources)
- **Inverse source localization** (regression pipelines for 1, 2, and 3 sources)
- **Unified evaluation suites** for reproducible benchmarking
- **Physics-informed sampling and dataset generation**

The project is designed for:
- researchers in inverse problems,
- ML practitioners working with physics-based data,
- students exploring EM modeling and inverse source reconstruction,
- developers extending the framework to new geometries or source models.

---

## 📚 Wiki Structure

Use the following pages to navigate the documentation:

### **1. Installation & Quickstart**
How to install the package, set up the environment, and run the basic pipelines.  
➡️ *[Installation and Quickstart](Installation-and-Quickstart)*

### **2. User Guide**
Step-by-step instructions for:
- running surrogate models,
- generating datasets,
- training classification and regression models,
- running evaluation suites.  
➡️ *[User Guide](User-Guide)*

### **3. Developer Guide**
For contributors and advanced users:
- project architecture,
- naming conventions,
- module responsibilities,
- how to extend the framework.  
➡️ *[Developer Guide](Developer-Guide)*

### **4. Theory Summary (Short Thesis)**
A concise, English-language summary of the theoretical background:
- forward EM problem,
- cylindrical harmonics,
- inverse source localization,
- ML-based surrogate modeling,
- evaluation methodology.  
➡️ *[Theory Summary](Theory-Summary)*

### **5. API Reference**
High-level documentation of the main public classes and functions:
- SurrogateEM
- PhysicsTM-compatible wrappers
- Dataset classes
- Regression and classification models  
➡️ *[API Reference](https://th0ma.github.io/inverse-source-em/inverse_source_em.html)*

---

## 🧭 Project Repository

The full source code is available on GitHub:  
https://github.com/th0ma/inverse-source-em

---

## 📝 About This Wiki

This wiki is maintained alongside the main project and evolves as new features, pipelines, and documentation become available.  
Contributions, suggestions, and improvements are welcome.


