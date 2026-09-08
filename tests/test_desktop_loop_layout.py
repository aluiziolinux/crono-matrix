"""Opt-in real Tk regression: CRONO_TEST_DESKTOP_LAYOUT=1 (requires display)."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


@unittest.skipUnless(os.environ.get("CRONO_TEST_DESKTOP_LAYOUT") == "1", "Requires an explicit graphical session")
class DesktopLoopLayoutTests(unittest.TestCase):
    def test_resizing_and_scaling_do_not_reenter_callbacks(self):
        import customtkinter as ctk
        from launch_model_ctk import CronoDesktop
        from web.services import LauncherWebState

        errors = []
        completed = []
        stages_done = []
        wrap_updates = []
        original_configure = ctk.CTkLabel.configure

        def counted_configure(label, *args, **kwargs):
            if "wraplength" in kwargs:
                wrap_updates.append(kwargs["wraplength"])
                if len(wrap_updates) > 150:
                    raise RuntimeError("Runaway wraplength callbacks (>150)")
            return original_configure(label, *args, **kwargs)

        class LayoutDesktop(CronoDesktop):
            def _run_task(self, *args, **kwargs):
                # Test real widgets without hardware scans/network/model jobs.
                pass

            def _poll_runtime(self):
                pass

            def report_callback_exception(self, exc, value, tb):
                errors.append(f"{exc.__name__}: {value}")
                self.quit()

        with tempfile.TemporaryDirectory() as directory:
            state = LauncherWebState(settings_file=Path(directory) / "settings.json")
            app = LayoutDesktop(state=state)
            stages = [(scale, page, geometry)
                      for scale in (0.78, 0.86, 1.0, 1.2)
                      for page, geometry in (("models", "1040x760"), ("mcp_loop", "900x680"), ("inference", "1200x800"), ("mcp_loop", "1040x760"))]

            def step(index=0):
                if index == len(stages):
                    completed.append(True)
                    app.quit()
                    return
                scale, page, geometry = stages[index]
                ctk.set_widget_scaling(scale)
                app.geometry(geometry)
                app.show_page(page)
                app.loop_status_label.configure(text=("Conexão local: teste de texto longo. " * 12) if index % 2 else "Conexão pronta.")
                stages_done.append(index)
                app.after(160, lambda: step(index + 1))

            app.after(250, step)
            app.after(30000, app.quit)
            try:
                with mock.patch.object(ctk.CTkLabel, "configure", counted_configure):
                    app.mainloop()
            finally:
                app.destroy()
                ctk.set_widget_scaling(1.0)
            self.assertFalse(errors, "\n".join(errors))
            self.assertTrue(completed, f"Layout stalled: stages={len(stages_done)}, wrap updates={len(wrap_updates)}")
            self.assertLess(len(wrap_updates), 100)
            print(f"Real Tk: {len(stages_done)} stages, {len(wrap_updates)} wrap updates, no callback errors")


if __name__ == "__main__":
    unittest.main()
