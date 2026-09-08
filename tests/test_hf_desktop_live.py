"""Real Tk + official HF MCP; explicitly opt in with CRONO_TEST_HF_DESKTOP=1.

Uses an isolated settings file, no hardware/model jobs or personal config writes.
"""
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('CRONO_TEST_HF_DESKTOP') == '1', 'Requires display and official HF network access')
class HFDesktopLive(unittest.TestCase):
    def test_actual_widgets_search_details_preview_and_resize(self):
        import customtkinter as ctk
        from launch_model_ctk import CronoDesktop
        from web.services import LauncherWebState
        errors, done = [], []

        class ExplorerDesktop(CronoDesktop):
            def _run_task(self, action, *args, **kwargs):
                if getattr(action, '__name__', '') == '_initial_load':
                    return
                return super()._run_task(action, *args, **kwargs)

            def _poll_runtime(self):
                pass

            def report_callback_exception(self, exc, value, tb):
                errors.append(f'{exc.__name__}: {value}')
                self.quit()

        with tempfile.TemporaryDirectory(prefix='crono-hf-tk-') as directory:
            state = LauncherWebState(settings_file=Path(directory) / 'settings.json')
            app = ExplorerDesktop(state=state)
            app.show_page('radar')
            app.geometry('1200x850')
            stages = []

            def step(index=0):
                if app._busy:
                    app.after(100, lambda: step(index))
                    return
                try:
                    if index == 0:
                        app.hub_kind.set('Datasets')
                        app.hub_query.set('demo1')
                        app.hub_sort.set('Downloads')
                        app._hub_search()
                    elif index == 1:
                        self.assertGreater(len(app.hub_results.winfo_children()), 1)
                        app._hub_request('details', identifier='lhoestq/demo1', resource='dataset')
                    elif index == 2:
                        self.assertIn('train', app.hub_document.get('1.0', 'end'))
                        app.hub_config.set('default')
                        app.hub_split.set('train')
                        app._hub_preview()
                    elif index == 3:
                        self.assertIn('Rows', app.hub_document.get('1.0', 'end'))
                        self.assertEqual(app._hub_selected, ('lhoestq/demo1', 'dataset'))
                        app.geometry('1040x760')
                        ctk.set_widget_scaling(.86)
                    elif index == 4:
                        app.geometry('900x680')
                        ctk.set_widget_scaling(.78)
                    else:
                        self.assertGreater(app.hub_document.winfo_height(), 70)
                        self.assertLess(app.hub_status.winfo_rooty(), app.winfo_rooty() + app.winfo_height())
                        screenshot = os.environ.get('CRONO_HF_SCREENSHOT')
                        if screenshot:
                            import subprocess
                            subprocess.run(['import', '-window', str(app.winfo_id()), screenshot], check=True, timeout=10)
                        done.append(True)
                        app.quit()
                        return
                    stages.append(index)
                    app.after(350, lambda: step(index + 1))
                except Exception as exc:
                    errors.append(str(exc))
                    app.quit()

            app.after(500, step)
            app.after(150000, app.quit)
            try:
                app.mainloop()
            finally:
                app.destroy()
                ctk.set_widget_scaling(1)
            self.assertFalse(errors, '\n'.join(errors))
            self.assertTrue(done, f'Stalled at {stages}')
            print('LIVE Tk: dataset search, details, five-row preview, 1200/1040/900 widths; no callback errors')
