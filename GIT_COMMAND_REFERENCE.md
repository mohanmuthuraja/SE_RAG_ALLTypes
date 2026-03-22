# Git Command Reference Guide
## Pushing Cloned Repositories to Your Own GitHub Account

---

## Table of Contents
1. [Quick Reference](#quick-reference)
2. [Method 1: Change Remote URL](#method-1-change-remote-url-simplest)
3. [Method 2: Keep Both Remotes](#method-2-keep-both-remotes-advanced)
4. [Method 3: Using VS Code](#method-3-using-vs-code-gui)
5. [Method 4: Fork First](#method-4-fork-first-best-practice)
6. [Security Checklist](#security-checklist-before-pushing)
7. [Common Git Commands](#common-git-commands)
8. [Troubleshooting](#troubleshooting)
9. [GitHub Authentication](#github-authentication)

---

## Quick Reference

### Scenario: You cloned someone else's repo and want to push to YOUR GitHub

```bash
# 1. Navigate to project
cd "path/to/your/project"

# 2. Check current remote
git remote -v

# 3. Remove old remote
git remote remove origin

# 4. Add YOUR repository (create it on GitHub first!)
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# 5. Verify
git remote -v

# 6. Push
git push -u origin main
```

---

## Method 1: Change Remote URL (Simplest)

### Step 1: Create Your Repository on GitHub
1. Go to https://github.com/new
2. Repository name: `your-project-name`
3. **DO NOT** initialize with README, .gitignore, or license
4. Click **Create repository**
5. Copy the repository URL

### Step 2: Navigate to Your Project
```bash
cd "C:\path\to\your\project"
```

### Step 3: Check Current Remote
```bash
git remote -v
```

**Output:**
```
origin  https://github.com/original-owner/original-repo.git (fetch)
origin  https://github.com/original-owner/original-repo.git (push)
```

### Step 4: Remove Old Remote
```bash
git remote remove origin
```

### Step 5: Add Your Repository
```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

### Step 6: Verify Remote Changed
```bash
git remote -v
```

**Expected Output:**
```
origin  https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git (fetch)
origin  https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git (push)
```

### Step 7: Push to Your Repository
```bash
# Push main branch
git push -u origin main

# Or push all branches
git push -u origin --all

# Push tags (if any)
git push --tags
```

---

## Method 2: Keep Both Remotes (Advanced)

Use this when you want to keep the original repo connection.

### Rename Original Remote to 'upstream'
```bash
git remote rename origin upstream
```

### Add Your Repository as 'origin'
```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

### Verify Both Remotes
```bash
git remote -v
```

**Output:**
```
origin     https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git (fetch)
origin     https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git (push)
upstream   https://github.com/original-owner/original-repo.git (fetch)
upstream   https://github.com/original-owner/original-repo.git (push)
```

### Push to Your Repository
```bash
git push -u origin main
```

### Pull Updates from Original Repository
```bash
# Fetch updates from original
git fetch upstream

# Merge into your branch
git merge upstream/main

# Or rebase
git rebase upstream/main
```

---

## Method 3: Using VS Code (GUI)

### Remove Old Remote
1. Open project in VS Code
2. Press `Ctrl + Shift + P` (or `Cmd + Shift + P` on Mac)
3. Type: `Git: Remove Remote`
4. Select `origin`

### Add New Remote
1. Press `Ctrl + Shift + P`
2. Type: `Git: Add Remote`
3. Enter URL: `https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git`
4. Name: `origin`

### Push
1. Click **Source Control** icon (left sidebar)
2. Click **"..."** menu → **Push to...**
3. Select `origin`
4. Select branch `main`

---

## Method 4: Fork First (Best Practice)

### For Future Projects

#### Step 1: Fork on GitHub
1. Go to original repository
2. Click **Fork** button (top right)
3. GitHub creates a copy under YOUR account

#### Step 2: Clone YOUR Fork
```bash
git clone https://github.com/YOUR_USERNAME/FORKED_REPO.git
cd FORKED_REPO
```

#### Step 3: Add Original as Upstream (Optional)
```bash
git remote add upstream https://github.com/original-owner/original-repo.git
```

#### Now You Can:
```bash
# Push to your fork
git push origin main

# Pull updates from original
git pull upstream main
```

---

## Security Checklist (Before Pushing)

### Check for Sensitive Files
```bash
# Verify .gitignore exists
cat .gitignore

# Check what's being tracked
git status

# List all tracked files
git ls-files
```

### Ensure .env is NOT Tracked
```bash
# Check if .env is in status
git status | grep .env

# If it appears, remove it
git rm --cached .env
git commit -m "Remove .env from tracking"
```

### Verify .gitignore Contains
```
.env
.env.local
*.env
uploaded_pdfs/
__pycache__/
venv/
*.pyc
```

### Remove .env from Git History (If Already Committed)
```bash
git rm --cached .env
git commit -m "Remove .env file from tracking"
git push origin main
```

**IMPORTANT:** If you pushed .env with API keys:
1. Regenerate your API keys immediately
2. Update local .env with new keys

---

## Common Git Commands

### Repository Information
```bash
# Check current remote
git remote -v

# Show remote details
git remote show origin

# List all branches
git branch -a

# Check current branch
git branch

# View commit history
git log --oneline
```

### Remote Management
```bash
# Add remote
git remote add origin URL

# Remove remote
git remote remove origin

# Rename remote
git remote rename old-name new-name

# Change remote URL
git remote set-url origin NEW_URL
```

### Branch Operations
```bash
# Create new branch
git checkout -b new-branch

# Switch branch
git checkout branch-name

# Delete branch
git branch -d branch-name

# Push branch to remote
git push -u origin branch-name
```

### Syncing
```bash
# Pull latest changes
git pull origin main

# Fetch without merging
git fetch origin

# Push to remote
git push origin main

# Force push (use carefully!)
git push origin main --force
```

### Staging and Committing
```bash
# Stage all files
git add .

# Stage specific file
git add filename

# Commit with message
git commit -m "Your commit message"

# Amend last commit
git commit --amend

# Unstage file
git reset HEAD filename
```

---

## Troubleshooting

### Error: "Permission denied"
**Problem:** Trying to push to someone else's repository

**Solution:**
```bash
# Create your own repo on GitHub, then:
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

---

### Error: "Updates were rejected"
**Problem:** Remote has changes you don't have locally

**Solution 1 - Pull First:**
```bash
git pull origin main --rebase
git push origin main
```

**Solution 2 - Force Push (Careful!):**
```bash
git push origin main --force
```

---

### Error: "Authentication failed"
**Problem:** GitHub no longer accepts passwords

**Solution:** Use Personal Access Token (PAT)
```bash
# When prompted:
Username: YOUR_USERNAME
Password: paste_your_PAT_here
```

See [GitHub Authentication](#github-authentication) section below.

---

### Error: "fatal: refusing to merge unrelated histories"
**Problem:** Local and remote have different commit histories

**Solution:**
```bash
git pull origin main --allow-unrelated-histories
git push origin main
```

---

### Error: "fatal: 'origin' does not appear to be a git repository"
**Problem:** No remote configured

**Solution:**
```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

---

### Check if .env is Tracked
```bash
# Method 1
git status | grep .env

# Method 2
git ls-files | grep .env

# Method 3
git check-ignore -v .env
```

If `.env` appears, remove it:
```bash
git rm --cached .env
echo ".env" >> .gitignore
git add .gitignore
git commit -m "Remove .env and add to .gitignore"
git push origin main
```

---

## GitHub Authentication

### Create Personal Access Token (PAT)

#### Step 1: Generate Token
1. Go to https://github.com/settings/tokens
2. Click **Generate new token** → **Generate new token (classic)**
3. Name: "Git Command Line Access"
4. Expiration: Choose duration
5. Select scopes:
   - ✅ **repo** (all sub-options)
   - ✅ **workflow** (if using GitHub Actions)
6. Click **Generate token**
7. **Copy the token** (you won't see it again!)

#### Step 2: Use Token
```bash
# When pushing:
git push -u origin main

# Enter credentials:
Username: YOUR_USERNAME
Password: paste_your_token_here
```

### Save Credentials (Windows)
```bash
# Use Git Credential Manager
git config --global credential.helper manager-core

# Now Git will remember your PAT
```

### Save Credentials (Mac/Linux)
```bash
# Cache for 1 hour
git config --global credential.helper cache

# Cache for specific time (e.g., 1 day)
git config --global credential.helper 'cache --timeout=86400'

# Store permanently (less secure)
git config --global credential.helper store
```

---

## Complete Workflow Example

### Scenario: Clone repo, modify, push to your GitHub

```bash
# 1. Clone the original repository
git clone https://github.com/original-owner/repo.git
cd repo

# 2. Make your changes
# ... edit files ...

# 3. Create .gitignore (if needed)
echo ".env" >> .gitignore
echo "venv/" >> .gitignore

# 4. Stage changes
git add .

# 5. Commit
git commit -m "Add my modifications"

# 6. Create new repo on GitHub
# Go to https://github.com/new and create it

# 7. Change remote to your repo
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git

# 8. Push
git push -u origin main

# 9. Verify on GitHub
# Go to https://github.com/YOUR_USERNAME/YOUR_REPO
```

---

## Best Practices

### ✅ DO:
- Always check `git status` before committing
- Use meaningful commit messages
- Create `.gitignore` before first commit
- Keep sensitive data in `.env` files
- Use branches for features
- Pull before pushing
- Verify remotes with `git remote -v`

### ❌ DON'T:
- Commit API keys or passwords
- Force push to shared branches
- Commit large binary files
- Use vague commit messages like "update"
- Push to someone else's repository
- Ignore merge conflicts

---

## Quick Command Cheatsheet

```bash
# Repository Setup
git init                          # Initialize new repo
git clone URL                     # Clone repository

# Remote Management
git remote -v                     # View remotes
git remote add origin URL         # Add remote
git remote remove origin          # Remove remote
git remote rename old new         # Rename remote
git remote set-url origin URL     # Change URL

# Status & Info
git status                        # Check status
git log --oneline                 # View history
git diff                          # See changes

# Staging & Committing
git add .                         # Stage all
git add file                      # Stage file
git commit -m "message"           # Commit
git commit --amend                # Modify last commit

# Syncing
git pull origin main              # Pull changes
git push origin main              # Push changes
git push -u origin main           # Push & set upstream
git fetch origin                  # Fetch without merge

# Branching
git branch                        # List branches
git checkout -b new-branch        # Create & switch
git checkout branch               # Switch branch
git merge branch                  # Merge branch

# Cleanup
git rm --cached file              # Untrack file
git reset HEAD file               # Unstage file
git clean -fd                     # Remove untracked files
```

---

## Additional Resources

### Official Documentation
- Git Documentation: https://git-scm.com/doc
- GitHub Docs: https://docs.github.com

### Interactive Learning
- Learn Git Branching: https://learngitbranching.js.org/
- Git Cheat Sheet: https://education.github.com/git-cheat-sheet-education.pdf

### GUI Tools
- GitHub Desktop: https://desktop.github.com/
- GitKraken: https://www.gitkraken.com/
- Sourcetree: https://www.sourcetreeapp.com/

---

## Notes

- Replace `YOUR_USERNAME` with your actual GitHub username
- Replace `YOUR_REPO_NAME` with your repository name
- Replace `main` with your branch name if different (`master`, `develop`, etc.)
- On Windows, use Git Bash or PowerShell for best results
- Commands are case-sensitive on Mac/Linux

---

## License

This reference guide is free to use and share.

---

**Last Updated:** March 2026

**Author:** Git Reference Guide for RAG Projects

**Version:** 1.0

---

## Support

If you encounter issues:
1. Check the [Troubleshooting](#troubleshooting) section
2. Verify your Git installation: `git --version`
3. Check GitHub status: https://www.githubstatus.com/
4. Review error messages carefully

---

*Happy Coding! 🚀*
