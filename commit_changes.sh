#!/bin/bash

# Commit changes script for OpenVINO Video Pipeline
# Run this after every prompt/interaction that makes changes

echo "Committing changes..."
git add .
git commit -m "Auto commit after changes"

echo "Changes committed. Do not push."