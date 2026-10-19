#!/bin/bash
kill -TERM -- -81952 2>/dev/null; sleep 3; kill -KILL -- -81952 2>/dev/null; echo stopped
