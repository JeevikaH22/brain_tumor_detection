# Brain Tumor Classification Project 🧠

An end-to-end Machine Learning project that uses a Convolutional Neural Network (CNN) to detect and classify brain tumors from medical imaging scans. The project includes a trained PyTorch model, a web interface for easy inference, and is fully containerized.

---

## 🛠️ Tech Stack

* **Deep Learning:** PyTorch (Model trained and saved as `brain_tumor_cnn.pth`)
* **Analysis & Training:** Jupyter Notebook (`model.ipynb`)
* **Web Framework:** Flask / Python (`app.py` & `templates/index.html`)
* **Deployment:** Docker

---
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/brain_tumor_project.git](https://github.com/YOUR_USERNAME/brain_tumor_project.git)
   cd brain_tumor_project
   ```
   ---
   🐳 Docker Deployment
The deployment pipeline is fully containerized for consistency across environments.
The Dockerfile included in this repository was entirely vibecoded.
---
Because the trained weights file (brain_tumor_cnn.pth) exceeds standard GitHub file size limitations, this repository utilizes Git LFS (Large File Storage).

If you are cloning this repository, make sure you have Git LFS installed locally to pull the actual model weights rather than the text pointer:
```
git lfs pull
```
