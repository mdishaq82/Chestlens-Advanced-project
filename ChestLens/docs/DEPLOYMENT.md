# Run and publish ChestLens

## 1. Present the demo from a laptop

Extract the release and double-click `Start-ChestLens.cmd`. A local web server starts and opens your browser. All model assets are in the archive. A minute before the interview, upload `public/research/case-1.png` to warm the model. If the default port is busy, the launcher chooses an available port. Use a current Edge or Chrome browser.

A built example loads saved scores from the release. A new upload runs the model. Browser input uses the browser's resampler. The Python API uses Pillow, so differently sized input images may produce slightly different scores across engines. The five bundled 160 × 160 PNGs are parity examples.

## 2. Run the actual FastAPI backend on Windows

Install 64-bit Python 3.12. The Git-clone route also needs Node.js 22.12 or newer. From PowerShell in the project folder:

```powershell
.\Setup-Windows.ps1
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 7860
```

If PowerShell script execution is restricted, use these commands in the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860`. With a Git clone, build the frontend first. Run `npm ci` and `npm run build` inside `frontend`, then return to the project root. The Docker build performs this automatically.

To check the Python service in a second PowerShell window:

```powershell
curl.exe http://127.0.0.1:7860/api/health
curl.exe -H "Content-Type: image/png" --data-binary "@public/research/case-1.png" http://127.0.0.1:7860/api/predict
```

Health returns `ready: true`. Prediction returns four scores in the model-card order and one 5 × 5 heatmap per finding. The API accepts the image as the binary request body. Input limit is 8 MiB and 16 megapixels.

## 3. Push the project to your GitHub account

Install Git and GitHub CLI. Open PowerShell **inside the extracted ChestLens folder**, then run:

```powershell
gh auth login
git init -b main
git add .
git status --short
git commit -m "Release trained ChestLens research workbench"
gh repo create chestlens-research --public --source=. --remote=origin --push
gh repo view --web
```

Use `--private` if you want a private GitHub repository. If the name is taken, choose an unused name. If Git asks for an author, configure your own name and email in this repository and rerun the commit. The status preview should include the source, Dockerfile, public model export, PyTorch checkpoint and docs. Raw scans, the Python environment, node_modules and the duplicated browser build are excluded by `.gitignore`. The largest tracked file is the checkpoint at roughly 28 MB.

On GitHub, open **Actions → Verify project** for the frontend build and regression tests. The README displays the measured results immediately. Add your live demo URL to the repository's **About → Website** field after deployment. For later updates, use `git status`, `git add`, `git commit`, then `git push`.

## 4. Deploy the Python service with Docker

From the project root, with Docker Desktop running:

```powershell
docker build -t chestlens:1 .
docker run --rm -p 7860:7860 chestlens:1
```

Open `http://localhost:7860` and check `/api/health`. The multi-stage image builds React, installs CPU PyTorch and runs FastAPI as a non-root user. It uses packaged weights. Startup requires no training or dataset download.

## 5. Publish on Render, then make the GitHub project public

Render deploys this project from a Git repository, so first create a **private** GitHub repository and push the project there. This keeps the source private while you deploy the public demo. Then, in Render, create a **New → Web Service**, connect the private repository, choose **Docker**, and set the health check path to `/api/health`. The Docker image binds to `0.0.0.0` and uses Render's `PORT` value (default `10000`). When the Render service is healthy, test its `/api/health` endpoint and upload a sample X-ray. Finally, if you want the source code public too, change the GitHub repository visibility to **Public** in **Settings → General → Danger Zone → Change visibility**.

This is an educational research demo, not a diagnostic service. Keep that limitation visible when sharing it.

## 6. Publish an interviewer-accessible link

A Hugging Face Docker Space can run this same Python service. Sign in to your own Hugging Face account. Use a new Space name and a token with permission to create repositories in your account. Enter credentials only at the CLI login prompt.

```powershell
.\.venv\Scripts\python.exe -m pip install "huggingface_hub>=1,<2"
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe -m scripts.publish_space YOUR_USERNAME/chestlens-research --public
```

Replace `YOUR_USERNAME` with your account name. Omit `--public` for owner-controlled access. The script creates a new Space, uploads the files needed for deployment, and prints the page for its build logs. It stops if the name already exists. Open the Space after its status becomes **Running**, try an example, upload a de-identified PNG, then copy the Space URL into GitHub. Hosting plans and resource limits depend on your account. Standard CPU hardware is sufficient for the packaged inference code.

[GitHub CLI repository creation](https://cli.github.com/manual/gh_repo_create) · [Docker Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-docker)
