"""``python -m kvt`` entry point; ``kill -USR1 <pid>`` dumps every thread's stack to stderr (the step log)."""

import faulthandler
import signal

from kvt.cli import main

faulthandler.register(signal.SIGUSR1, all_threads=True)
raise SystemExit(main())
