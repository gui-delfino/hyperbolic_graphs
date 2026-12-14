# Uploading this folder to GitHub

This folder is organized as a repository root and includes a `.gitignore`. Before publishing, add a license selected by the authors; none has been assumed here.

From Terminal, change into this folder and initialize the repository:

```sh
cd /Users/guilhermedelfino/hyperbolic_graphs
git init
git add README.md GITHUB_UPLOAD.md INSTALL_LOCALLY.txt CONTENTS.txt .gitignore 2D 3D
git commit -m "Add 2D and 3D hyperbolic graph data"
git branch -M main
git remote add origin https://github.com/USERNAME/hyperbolic_graphs.git
git push -u origin main
```

Replace `USERNAME` with the GitHub account or organization and create the empty GitHub repository first. To create a citable archival version, tag a release after the repository is published and enable the GitHub-to-Zenodo integration.
