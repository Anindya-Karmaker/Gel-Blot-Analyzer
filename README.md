<h1>Gel Blot Analyzer</h1>

**Gel Blot Analyzer** is a comprehensive desktop application designed to streamline the annotation, analysis, and presentation of gel electrophoresis images. Built for researchers, students, and scientists, this tool simplifies the often tedious process of preparing gel images (SDS-PAGE, Western Blots, DNA gels, etc.) for lab notebooks, presentations, and publications.

From precise labeling and molecular weight prediction to powerful densitometric analysis, Gel Blot Analyzer combines essential imaging tools into a single, intuitive workflow.

> 🤖 **New in v9.8.0 — AI Agent Control:** Starting from version 9.8.0, the full application can be automatically controlled by AI agents such as **Claude Code**, **Cursor**, **Ollama**, and others. Just describe what you want in plain language (e.g., *"crop the gel, label the lanes, add Precision Plus markers on both sides, and point an arrow at the band in lane 3"*) and the agent will operate Gel Blot Analyzer for you. Tested with Claude Opus, DeepSeek v4.1 Flash, llama3.2. Frontier models perform significantly better. Local models need very specific prompt to be more accurate and to prevent hallucination.

> 🛠️ **New in v9.9.7.1:** Auto Gel and Auto Lane Analysis now find a ladder covered by an overlapped blot, colorimetric blots photographed on a dark tray are no longer inverted, and the Channel Mixer has a **Bands** option (Auto / Dark / Light) next to Color, so overlapped images look the same in the main window and in Multi-Image Overlay. See the [release notes](https://github.com/Anindya-Karmaker/Gel-Blot-Analyzer/releases/tag/GBA_v9.9.7.1).

> 🐧 **New in v9.9.7 — Linux and Debian release:** Gel Blot Analyzer now runs on Linux. A Debian package (`.deb`) installs it on Debian, Ubuntu, Linux Mint and other Debian-based systems, and a portable `.tar.gz` runs on other Linux distributions. See [Installation and Usage](#installation-and-usage).

> **Specific Prompt Example:** There are X number of lanes; rotate, crop and then use auto-gel-analysis with a target lane of X and use "Ladder Name e.g Precision Plus All Blue" on lanes 1 and 10 and label it MWM,a,b,c,d,e,f,g,h,MWM. Do densitometry analysis with a minimum prominence of >=0.01 but test to eliminate noise but carefully match the ladder bands. Give me the PDF report after analysis.

<!-- Badges -->
<p>
  <img src="https://img.shields.io/github/downloads/Anindya-Karmaker/Gel-Blot-Analyzer/total" alt="GitHub Downloads">
  <img src="https://komarev.com/ghpvc/?username=Anindya-Karmaker&repo=Gel-Blot-Analyzer&label=Page%20Views&color=brightgreen&style=flat-square" alt="Page Views">
  <img src="https://img.shields.io/github/license/Anindya-Karmaker/Gel-Blot-Analyzer?style=flat-square&color=orange" alt="License">
  <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey?style=flat-square" alt="Platforms: macOS, Windows, Linux">
</p>

<!-- Download buttons: unsigned packages (GitHub, SourceForge) and the signed Windows package (Microsoft Store) -->
<p>
  <a href="https://github.com/Anindya-Karmaker/Gel-Blot-Analyzer/releases/latest" title="Unsigned packages for macOS, Windows and Linux (Debian)"><img src="https://img.shields.io/badge/⬇%20Download-macOS%20%7C%20Windows%20%7C%20Linux-2ea44f?style=for-the-badge&logo=github&logoColor=white" alt="Download the latest release for macOS, Windows and Linux"></a>
  <a href="https://apps.microsoft.com/detail/9MZPMZ7LLR5R" title="Signed Windows package"><img height="28" src="https://get.microsoft.com/images/en-us%20dark.svg" alt="Get the signed package from the Microsoft Store"></a>
  <a href="https://sourceforge.net/projects/gel-blot-analyzer/"><img src="https://img.shields.io/badge/Download-SourceForge-FF6600?style=for-the-badge&logo=sourceforge&logoColor=white" alt="Download from SourceForge"></a>
</p>

<p align="center">
  <img src="docs/images/main_window.png" width="900" alt="Gel Blot Analyzer main window with an annotated gel and the Markers tab">
</p>


## Key Features

| Feature                  | Description                                                                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **AI Agent Control** *(New in v9.8.0)* | The full application can be automatically controlled by AI agents such as Claude Code, Cursor, Ollama, and others. Open images, adjust contrast, crop, place markers, annotate, run densitometry, and export results through natural-language instructions. (NEW RELEASE COMING SOON!) |
| **Cross-Platform** *(Linux added in v9.9.7)* | Runs on macOS, Windows and Linux; a Debian package (`.deb`) is provided for Debian, Ubuntu and other Debian-based systems. |
| **Broad Format Support** | Works with most common image formats (TIFF, PNG, BMP, JPG) from any imaging device.                                                       |
| **Image Transformation** | Integrated toolkit for cropping, rotation, alignment, and perspective (skew) correction.                                                  |
| **Advanced Adjustments** | Fine-tune image levels (black/white points) and gamma to visualize faint bands without altering raw data for analysis.                      |
| **Effortless Annotation**| Place standard (L/R/Top) or fully custom markers. Draw lines, arrows, and shapes with custom fonts, colors, and sizes.                     |
| **Densitometry Suite**   | Perform quantitative analysis by defining lanes with rectangular or quadrilateral selections to handle skewed gels.                       |
| **Peak Analysis**        | Features multiple background subtraction methods (Rolling Ball, Valley-to-Valley) and tunable peak detection for accurate band quantification. |
| **MW Prediction**        | Predict the molecular weight of unknown bands using a standard curve generated from your markers with multiple regression models.         |
| **Glycan/Oligomer Analysis**| Visualize and predict different protein bands based on glycosylation sites and dimer, trimer, tetramer or other oligomer configuration.         |
| **Presets & Workflow**   | Save your favorite molecular weight marker layouts as presets. Undo/Redo support for a non-destructive workflow.                          |
| **Professional Output**  | Export your final annotated image with a transparent background, perfect for posters and publications.                                    |
| **Overlap Images** *(Updated in v9.9.7.1)* | Paste or drop more gels or blots onto an open image to build a multi-image figure; each image stays an editable layer (Image 1, Image 2, Image 3 …). Auto Overlap aligns any two images in one click, and the Multi-Image Overlay window lines up three or more gels by their MW markers or merges them as stain or fluorescence colors. Auto Gel and Auto Lane Analysis see every overlapped image, so a ladder under a blot is still measured. |
| **Robust & Stable**      | Includes a built-in exception logger to help diagnose any issues and ensure a stable user experience.                                       |

---

## Gallery

<p align="center">
  <em>Densitometry: lane profile, detected peaks and Rolling Ball background, with saturated bands flagged.</em><br>
  <img src="docs/images/densitometry_profile.png" width="700" alt="Densitometry profile and peak detection">
</p>
<p align="center">
  <em>Quantification with a standard curve and per-lane band tables.</em><br>
  <img src="docs/images/standard_curve.png" width="700" alt="Standard curve and band analysis results">
</p>
<p align="center">
  <em>Overlap Images: combine two gels or blots, then align, adjust and transform each one or both together.</em><br>
  <img src="docs/images/overlap_images.png" width="700" alt="Overlap Images tab with two placed images">
</p>
<p align="center">
  <em>Transform: rotation with guide grid, crop, padding, tapering skew and perspective correction.</em><br>
  <img src="docs/images/transform_perspective.png" width="700" alt="Transform tab with the alignment grid">
</p>
<p align="center">
  <em>Protein Analysis: sequence properties, glycosylation sites and oligomer/glycoform predictions.</em><br>
  <img src="docs/images/protein_analysis.png" width="700" alt="Protein Analysis window">
</p>
<p align="center">
  <em>AI Assistant Control: let Claude, Cursor, LM Studio or Ollama operate the app.</em><br>
  <img src="docs/images/ai_control.png" width="700" alt="AI Assistant Control settings">
</p>

---

## Video Tutorials

New to Gel Blot Analyzer? The video tutorials below cover everything from installation to advanced features.

### Getting Started

| # | Topic | Link |
|---|-------|-------|
| 1 | **Run on macOS** — Install and launch the app on macOS | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/k2s7uDWGY8o) |
| 2 | **Run on Windows 11** — Install and launch the app on Windows 11 | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/ooaNn7ndObU) |
| 3 | **Fast Gel Annotation** — See how GBA does annotation, labeling and densitometry of a gel under 10 minutes | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/TUMrwIfKwi8) |

### Core Features

| # | Topic | Link |
|---|-------|-------|
| 4 | **Annotating a Gel** — Add labels, markers, and shapes to your gel image | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/W1V9drcDOu8) |
| 5 | **Densitometry Analysis** — Quantify protein bands with lane and peak analysis tools | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/oMR0K-8osZc) |
| 6 | **Auto Gel Analysis** — Automatically detect lanes and bands for rapid quantification | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/BrTXRfM6gfU) |

### Advanced Features

| # | Topic | Link |
|---|-------|-------|
| 7 | **Advanced Image Settings & Custom Markers** — Fine-tune levels, gamma, and custom marker presets | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/BSH9DhLPttU) |
| 8 | **Advanced Perspective Correction** — Fix skewed or distorted gel images with quadrilateral correction | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/zDlFqZa_uRg) |

### Developer / Advanced Installation

| # | Topic | Link |
|---|-------|-------|
| 9 | **Advanced Installation using Anaconda (Windows)** — Set up a Conda environment and run from source on Windows | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/7ICkNIOJ7yw) |
| 10 | **Compiling on Windows** — Build a standalone `.exe` using PyInstaller | [![YouTube](https://img.shields.io/badge/Watch-YouTube-red?logo=youtube)](https://youtu.be/jH_2iS8lTHE) |

---

## Installation and Usage

### Option 1: Download the Pre-built Application (Recommended)

The easiest way to get started is to download the latest pre-built application for your operating system.

1.  Go to the **[Releases](https://github.com/Anindya-Karmaker/Gel-Blot-Analyzer/releases)** page of this repository.
2.  Download the appropriate file:
    *   **For macOS:** Download the `.dmg` file or the `.app.zip` file.
    *   **For Windows:** Download the `.zip` file for the application.
    *   **For Linux (Debian, Ubuntu and other Debian-based systems):** Download the `.deb` package and install it with `sudo apt install ./Gel.Blot.Analyzer_v<version>_arm64.deb`. For other Linux distributions, download the `.tar.gz` file.
3.  Unzip the file and run the application. No installation is needed (on Linux, the `.deb` installs the app into the applications menu and adds the `gel-blot-analyzer` command).

> **Note for macOS:** Since the application is not signed, it may not run directly. Copy the `.app` file to the Applications Folder, open Terminal, and run:
> ```bash
> xattr -cr "/Applications/Gel Blot Analyzer.app"
> ```
> 📹 See the [Run on macOS video](https://youtu.be/k2s7uDWGY8o) for a step-by-step walkthrough.

> **Note for Windows:** Despite being signed, Windows may show a warning since it is not from a widely-known publisher. Click **More Info** → **Run Anyway**.
> 📹 See the [Run on Windows 11 video](https://youtu.be/ooaNn7ndObU) for a step-by-step walkthrough.

> **Note for Linux:** A Debian build is available and runs on Linux (tested on Debian 13 with the XFCE desktop). The `.deb` installs the libraries and fonts the app needs. With the `.tar.gz`, unpack it and run `app/Gel Blot Analyzer`, or run `./install.sh` to add a menu entry for your user. The release package is built for 64-bit ARM (`arm64`/`aarch64`); on a 64-bit Intel/AMD PC, build the package yourself with `./linux_build.sh` (see below).

### Option 2: Run from Source (For Developers)

If you are a developer and want to run the script directly, you can use Conda for a stable environment.

#### Using Anaconda (Recommended for Stability)

📹 See the [Advanced Installation using Anaconda video](https://youtu.be/7ICkNIOJ7yw) for a full walkthrough on Windows.

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/Anindya-Karmaker/Gel-Blot-Analyzer.git
    cd Gel-Blot-Analyzer
    ```

2.  **Create a New Conda Environment:**
    ```bash
    conda env create -f environment.yml
    ```

3.  **Activate the Environment:**
    ```bash
    conda activate gel_analyzer_env
    ```

4.  **Run the Program:**
    ```bash
    python Gel_blot_analyzer.py
    ```

    > If you encounter errors due to missing libraries or C-code header mismatches (common on Windows), run:
    > ```bash
    > pip install --force-reinstall --no-cache-dir numpy scikit-image
    > ```

#### Using `pip`

1.  **Clone the Repository and navigate into it.**

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install requirements:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the program:**
    ```bash
    python Gel_blot_analyzer.py
    ```

---

## Building the Application from Source

📹 See the [Compiling on Windows video](https://youtu.be/jH_2iS8lTHE) for a full walkthrough.

If you wish to compile the application yourself, you will need `pyinstaller`.

1.  **Activate your Python environment** (either Conda or venv).

2.  **Install PyInstaller:**
    ```bash
    pip install pyinstaller
    ```

3.  **Run the Build Command** using the pre-configured `.spec` files:

    *   **On macOS:**
        ```bash
        pyinstaller build_macos.spec
        ```

    *   **On Windows:**
        ```bash
        pyinstaller build_windows.spec
        ```

    *   **On Linux (Debian / Ubuntu):** one script installs the build tools and the tested library versions, builds the app and packages it as a `.deb` and a `.tar.gz`:
        ```bash
        ./linux_build.sh
        ```

4.  The final, self-contained application will be located in the `dist` folder.

---

## Limitations

Despite my every attempt to fix all the bugs, sometimes some minor commands can crash the program due to the user changing parameters beyond the scope. If you want to revert the changes and set the software to the default settings, please open the Run Command (Windows key + R) and copy the following code and click ok.

 ```bash
cmd /c if exist "%USERPROFILE%\.gel_blot_analyzer\Gel_Blot_Analyzer_preset_config.txt" del /f /q "%USERPROFILE%\.gel_blot_analyzer\Gel_Blot_Analyzer_preset_config.txt"
```

If you notice any crashes or problems, feel free to send me the error_log.txt file, which will be in the same folder as the application.

---

## Grant Information

The authors gratefully acknowledge financial support from the National Science Foundation (NSF grant # IIP-2016563) and McDonald-Nandi lab at UC Davis. This grant funded the Alpha-1 antitrypsin project, which served as a case study for demonstrating the utility of the software.

---

## Citation

If you are using this software for poster/paper publication, please cite it using the Zenodo DOI:

[![DOI](https://zenodo.org/badge/908003915.svg)](https://doi.org/10.5281/zenodo.21963676)

The citation metadata are in [`CITATION.cff`](CITATION.cff): use **Cite this repository** in the sidebar of this page for APA or BibTeX.

**APA style**

Karmaker, A., Nandi, S., & McDonald, K. (2026). *Gel-Blot-Analyzer (GBA)* (Version 9.9.7.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21963676

**BibTeX**

```bibtex
@software{Karmaker_Gel_Blot_Analyzer_2026,
  author    = {Karmaker, Anindya and Nandi, Somen and McDonald, Karen},
  title     = {Gel-Blot-Analyzer (GBA)},
  version   = {9.9.7.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21963676},
  url       = {https://github.com/Anindya-Karmaker/Gel-Blot-Analyzer}
}
```

The DOI above always resolves to the latest version. To cite exactly v9.9.7.1, use its version DOI [10.5281/zenodo.25853801](https://doi.org/10.5281/zenodo.25853801).

---

## Acknowledgement

I am grateful to the McDonald-Nandi and Zhao lab at UC Davis for their input and continuous support.

---

## Disclaimer

AI (Claude Opus and Google Gemini) was used to improve the code and expedite bug fixing!

---
