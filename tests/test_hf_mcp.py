"""Offline contracts plus opt-in, non-mocked official MCP integration.

CRONO_TEST_HF_LIVE=1 enables remote tests. No model load, downloads or personal
configuration writes. Unit fixtures validate contracts, not remote availability.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import hf_hub_mcp as hf
import mcp_loop

ROOT = Path(__file__).resolve().parents[1]


class HuggingFaceContracts(unittest.TestCase):
    def test_no_network_on_initialization_and_invalid_inputs(self):
        with mock.patch('urllib.request.urlopen', side_effect=AssertionError('unexpected network')):
            explorer = hf.Explorer()
            hf.tools()
            hf.client_exports(ROOT, 'n', '/unused')
            for value in ('https://example.com/repo', '../../secret', 'owner/name/extra'):
                with self.assertRaises(ValueError):
                    explorer.details(value)
            with self.assertRaises(ValueError):
                explorer.search('x' * 201)
            with self.assertRaises(ValueError):
                explorer.search('model', 'invalid')
            with self.assertRaises(ValueError):
                explorer.preview('owner/repo', '', 'train')

    def test_bounded_cache_and_error_is_not_silently_cached(self):
        explorer = hf.Explorer()
        calls = []
        def fetch():
            calls.append(True)
            return {'items': []}
        first = explorer._cached('same', fetch)
        second = explorer._cached('same', fetch)
        self.assertFalse(first['cached'])
        self.assertTrue(second['cached'])
        self.assertEqual(len(calls), 1)
        second['items'].append('mutation')
        self.assertEqual(explorer._cached('same', fetch)['items'], [])
        for index in range(40):
            explorer._cached(index, fetch)
        self.assertEqual(len(explorer.cache), 32)
        with self.assertRaises(ValueError):
            explorer._cached('error', lambda: (_ for _ in ()).throw(ValueError('offline')))
        self.assertNotIn('error', explorer.cache)

    def test_combined_command_preserves_sampling_and_independent_servers(self):
        from launch_model_core import OptimalParams
        from web.services import LauncherWebState
        if __package__:
            from .test_launcher_runtime import LauncherRuntimeTests
        else:  # unittest discover -s tests imports modules without a package
            from test_launcher_runtime import LauncherRuntimeTests
        hardware, metadata = LauncherRuntimeTests._qwen35_fixture()
        optimal = OptimalParams(hardware, metadata)
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / 'settings.json'
            state = LauncherWebState(settings_file=settings)
            baseline = None
            for loop in ('n', 'y'):
                for enabled in ('n', 'y'):
                    final = state._optimal_values(optimal, metadata)
                    final.update(mcp_loop.defaults(ROOT))
                    final.update(model_path=metadata.path, mcp_loop_python=sys.executable,
                                 mcp_loop_enabled=loop, hf_mcp_enabled=enabled,
                                 mcp_config_json='{"mcpServers":{"manual":{"command":"manual"}}}',
                                 mcp_native_json='{"mcpServers":{"native":{"command":"native"}}}')
                    mcp_loop.attach(ROOT, final)
                    hf.attach(ROOT, final, settings)
                    command = optimal.build_cmd(final)
                    if loop == 'y' or enabled == 'y':
                        self.assertEqual(command.count('--mcp-servers-json'), 1)
                        servers = json.loads(command[command.index('--mcp-servers-json') + 1])['mcpServers']
                        expected = {'manual', 'native'} | ({'loopengt'} if loop == 'y' else set()) | ({'crono_huggingface'} if enabled == 'y' else set())
                        self.assertEqual(set(servers), expected)
                    sampling = {flag: command[command.index(flag) + 1] for flag in ('--temp', '--top-p', '--cache-type-k', '--cache-type-v', '--n-gpu-layers')}
                    if baseline is None:
                        baseline = sampling
                    self.assertEqual(sampling, baseline)
            final['hf_mcp_enabled'] = 'n'
            hf.attach(ROOT, final, settings)
            self.assertNotIn('hf_mcp_json', final)

    def test_conflict_does_not_overwrite_user_server(self):
        final = {'hf_mcp_enabled': 'y', 'mcp_config_json': '{"mcpServers":{"crono_huggingface":{"command":"user"}}}'}
        with self.assertRaises(ValueError):
            hf.attach(ROOT, final, '/unused')
        self.assertIn('user', final['mcp_config_json'])

    def test_preference_persistence_and_secret_free_client_exports(self):
        from web.services import LauncherWebState
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'settings.json'
            state = LauncherWebState(settings_file=path)
            self.assertEqual(state.hf_mcp_enabled, 'n')
            with mock.patch('urllib.request.urlopen', side_effect=AssertionError('unexpected network')):
                state.configure_hf_mcp('y')
            self.assertEqual(LauncherWebState(settings_file=path).hf_mcp_enabled, 'y')
            with mock.patch.dict(os.environ, {'HF_TOKEN': 'secret-not-to-export'}):
                export = hf.client_exports(ROOT, 'y', path)
            self.assertNotIn('secret-not-to-export', json.dumps(export))
            self.assertIn('crono_huggingface', export['opencode_mcp'])
            state.configure_hf_mcp('n')
            self.assertEqual(LauncherWebState(settings_file=path).hf_mcp_enabled, 'n')

    def test_templates_escape_external_content_and_preview_has_no_nested_form(self):
        from jinja2 import Environment, FileSystemLoader, select_autoescape
        env = Environment(loader=FileSystemLoader(ROOT / 'web/templates'), autoescape=select_autoescape())
        from web.hub_render import document
        env.filters['hub_document'] = document
        template = env.get_template('partials/hf_explore_results.html')
        result = {'id': 'owner/repo', 'resource': 'dataset', 'text': '<script>alert(1)</script>', 'preview': True}
        html = template.render(result=result)
        self.assertIn('&lt;script&gt;', html)
        self.assertNotIn('<script>', html)
        self.assertNotIn('<form', html)
        self.assertIn('Nenhum resultado', template.render(result={'items': [], 'resource': 'model'}))
        formatted = str(document('| Name | Value |\n|---|---|\n| <img src=x onerror=alert(1)> | `value` |'))
        self.assertIn('<table>', formatted)
        self.assertNotIn('<img', formatted)
        self.assertIn('&lt;img', formatted)

    def test_actual_stdio_handshake_and_disabled_gate_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / 'settings.json'
            settings.write_text('{"hf_mcp_enabled":"n"}')
            messages = [
                {'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}},
                {'id': 2, 'method': 'tools/list'},
                {'id': 3, 'method': 'tools/call', 'params': {'name': 'hf_search', 'arguments': {}}},
            ]
            process = subprocess.run([sys.executable, str(ROOT / 'hf_hub_mcp.py'), '--stdio', '--settings', str(settings)],
                                     input='\n'.join(json.dumps({'jsonrpc': '2.0', **m}) for m in messages) + '\n',
                                     text=True, capture_output=True, timeout=10, check=True)
            replies = [json.loads(line) for line in process.stdout.splitlines()]
            self.assertEqual(replies[0]['result']['serverInfo']['name'], 'crono-huggingface')
            self.assertEqual(len(replies[1]['result']['tools']), 5)
            self.assertTrue(replies[2]['result']['isError'])
            self.assertIn('desativado', replies[2]['result']['content'][0]['text'])
            self.assertFalse(process.stderr)

    def test_universal_profile_and_opencode_preserve_capabilities_and_other_mcps(self):
        from web import services
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = services.LauncherWebState(settings_file=root / 'settings.json')
            export = hf.client_exports(ROOT, 'y', state.settings_file)
            metadata = root / 'agent-local.json'
            config = root / 'opencode.jsonc'
            blender = {'type': 'local', 'command': ['blender-mcp']}
            config.write_text(json.dumps({'mcp': {'blender': blender}}))
            with mock.patch.multiple(services, AGENT_METADATA_FILE=metadata,
                                     AGENT_ENV_FILE=root / 'agent-local.env.sh',
                                     OPENCODE_GLOBAL_CONFIG=config, OPENCODE_GLOBAL_STATE=root / 'ownership.json'):
                state._write_universal_agent_profile('http://127.0.0.1:8080', 'local-test', 32768,
                    26000, ['text', 'image'], True, 'local', capabilities={'tool_call': True},
                    server_capabilities={'hub_mcp_exports': export})
                profile = json.loads(metadata.read_text())
                self.assertEqual(profile['mcp_servers'], export['mcp_servers'])
                self.assertEqual(profile['context_window'], 32768)
                self.assertEqual(profile['input_modalities'], ['text', 'image'])
                self.assertNotIn('audio', profile['input_modalities'])
                state.agent_info = {'model': 'local-test', 'endpoint': 'http://127.0.0.1:8080/v1',
                    'context_window': 32768, 'modalities': ['text', 'image'],
                    'reasoning_enabled': True, 'opencode_mcp': export['opencode_mcp']}
                state._activate_opencode_global()
                configured = json.loads(config.read_text())
                self.assertEqual(set(configured['mcp']), {'blender', 'crono_huggingface'})
                self.assertEqual(configured['mcp']['blender'], blender)
                state.agent_info['opencode_mcp'] = {}
                state._activate_opencode_global()
                self.assertEqual(json.loads(config.read_text())['mcp'], {'blender': blender})

    def test_active_model_requires_runtime_and_unproven_name_is_only_a_candidate(self):
        from web.services import LauncherWebState
        with tempfile.TemporaryDirectory() as directory:
            state = LauncherWebState(settings_file=Path(directory) / 'settings.json')
            with self.assertRaisesRegex(ValueError, 'Nenhum modelo'):
                state.hf_explore('active')
            state.process_state = 'running'
            state.runtime_effective = {'ready': True, 'context_window': 32768}
            state.model_path = '/unregistered/local-Q6_K.gguf'
            state.agent_info = {'model': 'local-Q6_K', 'modalities': ['text']}
            with mock.patch.object(state.hf_explorer, 'search', return_value={'items': []}) as search:
                result = state.hf_explore('active')
            search.assert_called_once_with('local')
            self.assertIn('candidatos', result['notice'])
            self.assertEqual(result['active']['context'], 32768)


@unittest.skipUnless(os.environ.get('CRONO_TEST_HF_LIVE') == '1', 'Opt-in official remote MCP')
class HuggingFaceLive(unittest.TestCase):
    def test_real_search_details_readme_dataset_preview_and_stdio(self):
        explorer = hf.Explorer()
        self.assertIn('hf_fs', explorer.probe()['tools'])
        models = explorer.search('Qwen3', 'model', 'downloads')
        self.assertTrue(models['items'])
        self.assertTrue(explorer.search('demo1', 'dataset', 'downloads')['items'])
        self.assertTrue(explorer.search('', 'space')['items'])
        self.assertTrue(explorer.details(models['items'][0]['id'])['text'])
        self.assertTrue(explorer.read_card('Qwen/Qwen3-0.6B')['text'])
        details = explorer.details('lhoestq/demo1', 'dataset')
        self.assertIn('train', details['text'])
        preview = explorer.preview('lhoestq/demo1', 'default', 'train')
        self.assertIn('rows', preview['text'].lower())
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / 'settings.json'
            settings.write_text('{"hf_mcp_enabled":"y"}')
            request = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                       'params': {'name': 'hf_details', 'arguments': {'identifier': 'lhoestq/demo1', 'resource': 'dataset'}}}
            process = subprocess.run([sys.executable, str(ROOT / 'hf_hub_mcp.py'), '--stdio', '--settings', str(settings)],
                                     input=json.dumps(request) + '\n', capture_output=True, text=True, timeout=90, check=True)
            reply = json.loads(process.stdout)
            self.assertFalse(reply['result']['isError'], reply)
            self.assertIn('train', reply['result']['content'][0]['text'])
        print('LIVE HF MCP: models, datasets, spaces, details, README, five-row preview, external stdio verified')
