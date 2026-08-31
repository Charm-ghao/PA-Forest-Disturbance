# Climate-related forest disturbances increasingly shape protected areas worldwide

[![Python Version](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the core processing, statistical analysis, and visualization scripts for the study:

> **Climate-related forest disturbances increasingly shape protected areas worldwide**  
> *Chuanwu Zhao, Huijie Zhao, Yaozhong Pan, Dongkai Yang, Guifei Jing, Liu Zhao, Hanyi Wu, Feng Zhao, Rupert Seidl*  
> **Correspondence:** Chuanwu Zhao ([chuanwu@buaa.edu.cn](mailto:chuanwu@buaa.edu.cn))

---

## 📖 Overview

Protected areas (PAs) are central to global biodiversity conservation. Using satellite-derived forest disturbance records and global attribution datasets from 2001 to 2025 across **69,256 forested terrestrial protected areas**, this study evaluates global disturbance rates, patch characteristics, and the increasing role of climate-related drivers (especially wildfire).



---

## 📦 Data Availability

The processed protected area disturbance metrics and attribution datasets (`.csv` files) are archived for research reproducibility:

* **Protected Area Disturbance Datasets (`.csv`):** Due to file size and ongoing updates, the primary data tables generated and analyzed in this study are available from the corresponding author upon reasonable request:
  * **Contact:** Chuanwu Zhao (赵传武)
  * **Email:** [chuanwu@buaa.edu.cn](mailto:chuanwu@buaa.edu.cn)
* **Public Raw Datasets:**
  * Global Forest Change (GFC v1.13): [Hansen et al., GLAD UMD](https://glad.earthengine.app/view/global-forest-change)
  * World Database on Protected Areas (WDPA): [Protected Planet](https://www.protectedplanet.net/)
  * Global Drivers of Forest Loss (GDFL v1.3): [Zenodo](https://zenodo.org/records/19485190)
  * Global High-resolution Forest Disturbance (GHFD): [Figshare](https://doi.org/10.6084/m9.figshare.28465178)
  * Drivers of Global Forest Loss (DGFL): [Curtis et al., Science 2018](https://doi.org/10.1126/science.aau3445)
  * Terrestrial Ecoregions of the World: [RESOLVE Ecoregions](https://ecoregions.appspot.com/)

---

## ⚙️ Requirements & Environment Setup

This project is implemented in **Python 3.9**. Compatibility with Python 3.9+ is recommended.

pandas>=1.5.0
numpy>=1.22.0
matplotlib>=3.6.0
cartopy>=0.21.0
pymannkendall>=1.4.2
openpyxl>=3.0.10
scipy>=1.9.0


