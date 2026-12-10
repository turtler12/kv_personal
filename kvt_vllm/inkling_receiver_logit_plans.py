"""Request-scoped CPU mmap attachments for the bounded calibration service."""

from kvt_vllm.inkling_live import LivePlans


class ScopedPlans(LivePlans):
    def release_views(self):
        for arena in self.arenas.values():
            arena.close()
        self.arenas.clear()

    def receipts(self, request, length):
        # Scheduler receipts are plain metadata, never borrowed tensor views.
        try:
            return super().receipts(request, length)
        finally:
            self.release_views()
