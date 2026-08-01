#!/bin/bash
cd /home/rishy/College/Projects/EmotionApp/
source venv/bin/activate
python app.py &
sleep 2
xdg-open http://127.0.0.1:5000
