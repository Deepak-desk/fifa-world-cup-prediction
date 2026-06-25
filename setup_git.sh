#!/bin/bash
# Professional Git setup script for FIFA World Cup Prediction project
set -e

echo "=== Initializing Git Version Control ==="

# 1. Navigate to the project directory
cd "/home/deepak-desk/fifa-world-cup-prediction"

# 2. Initialize Git if not already initialized
if [ ! -d ".git" ]; then
    git init
fi

# 3. Stage the files
git add .

# 4. Create the initial commit
git commit -m "Initial stable version of FIFA World Cup 2026 Prediction Platform"

# 5. Rename default branch to main
git branch -M main

# 6. Create and checkout the final-polish branch
git checkout -b final-polish

echo "=== Git setup complete! ==="
echo ""
echo "=== Verification ==="
echo "--- Git Status ---"
git status
echo ""
echo "--- Git Branches ---"
git branch
echo ""
echo "--- Git Log ---"
git log --oneline
