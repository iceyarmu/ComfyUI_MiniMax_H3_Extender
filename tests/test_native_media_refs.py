"""Exercise mixed conditioning on CPU using stand-ins for GPU encoders."""
import ast
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def load_function(filename, name, **namespace):
    tree = ast.parse((ROOT / filename).read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", None) == name]
    exec(compile(tree, filename, "exec"), namespace)
    return namespace[name]


class NativeMediaTests(unittest.TestCase):
    def test_sparse_socket_pairing_and_audio_vae(self):
        collect = load_function("extender.py", "_native_fl2va_media",
                                MAX_VIDEO_REFS=3, MAX_STANDALONE_AUDIO_REFS=3)
        sockets = dict(ref_video_2="motion", ref_video_audio_2="track", ref_audio_1="voice")
        with self.assertRaisesRegex(ValueError, "audio_vae"):
            collect(sockets, "match")
        refs = collect(dict(sockets, audio_vae="encoder"), "match")
        self.assertEqual(refs["ref_videos"], {"ref_video_1": "motion"})
        self.assertEqual(refs["ref_video_audios"], {"ref_video_audio_1": "track"})
        self.assertEqual(refs["ref_audios"], {"ref_audio_0": "voice"})
        self.assertIsNone(collect({}, "match"))

    def test_standalone_audio_numbering_after_video_soundtracks(self):
        namespace = dict(MAX_STANDALONE_AUDIO_REFS=3,
                         _AUDIO_TAG_RE=re.compile(r"<Audio\s+(\d+)>", re.I))
        select = load_function("extender.py", "_select_standalone_audio_refs_for_prompt", **namespace)
        plan = load_function("extender.py", "_build_standalone_audio_clip_plan", **namespace,
                             _select_standalone_audio_refs_for_prompt=select,
                             _duration_to_frames=lambda seconds: seconds * 24, FPS=24)
        clips = [{"prompt": tag, "duration": 8} for tag in ("<Audio 4>", "<Audio 3>", "<Audio 4>")]
        rows = plan(clips, ["voice", "music"], audio_offset=2)
        self.assertEqual([(slots, offsets) for _, slots, offsets in rows],
                         [([2], {2: 0}), ([1], {1: 0}), ([2], {2: 8})])

    def test_native_conditioning_keeps_both_anchors_and_media(self):
        native = Mock()
        conditioning = [[None, {"minimax_refs": ["motion", "voice"]}]]
        native.MiniMaxH3ReferenceToVideo.execute.return_value.result = conditioning, "latent"
        helpers = Mock()
        helpers.conditioning_set_values.side_effect = lambda cond, values: [
            [None, dict(cond[0][1], **values)]]
        build = load_function("fl2va_engine.py", "make_fl2va_conditioning",
                              _align_frame_count=lambda n: n, _resize=lambda img, *args: img,
                              node_helpers=helpers)
        with patch.dict(sys.modules, {"comfy_extras.nodes_minimax_h3": native}):
            cond, latent = build(Mock(), Mock(), "brief", 640, 480, 49,
                                 first_frame=["first"], last_frame=["last"],
                                 media_refs={"ref_audios": {"ref_audio_0": "voice"}})
        call = native.MiniMaxH3ReferenceToVideo.execute.call_args.kwargs
        self.assertEqual(call["ref_images"], {"ref_image_0": ["first"], "ref_image_1": ["last"]})
        self.assertEqual(call["ref_audios"], {"ref_audio_0": "voice"})
        self.assertEqual([k["resolved_frame_index"] for k in cond[0][1]["minimax_keyframes"]], [0, 48])
        self.assertEqual(cond[0][1]["minimax_refs"], ["motion", "voice"])
        self.assertEqual(latent, "latent")


if __name__ == "__main__":
    unittest.main()
