#!/bin/bash
kill -TERM -- -82038 2>/dev/null; sleep 5; kill -KILL -- -82038 2>/dev/null; echo stopped 82038
