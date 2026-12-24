import threading
import unittest
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch
from types import SimpleNamespace as Obj

import torch

from forge_autocast.engine import Session, signed_projection, split_signed


class NativeTests(unittest.TestCase):
    def test_signed_projection(self):
        raw = torch.tensor([[[[2., 1.], [3., -1.]]], [[[4., -1.], [5., 1.]]]])
        plain, signs = split_signed(raw, 1)
        values = torch.cat((plain, plain+1))
        result = signed_projection(values, signs)
        self.assertEqual(result.flatten().tolist(), [2., -3., -4., 5., 3., 4., 5., 6.])
        self.assertTrue(torch.equal(values[2:], result[2:]))
        with self.assertRaises(ValueError):
            split_signed(raw, 2)

    def test_padding_does_not_sign_extra_rows(self):
        raw = torch.tensor([[[[1.], [-1.]]]])
        value = torch.ones(2, 1, 3, 1)
        self.assertEqual(signed_projection(value, raw).flatten().tolist(), [1.,-1.,1.,1.,1.,1.])

    def test_snapref_does_not_enter_native_cache_or_sign_hook(self):
        proj = torch.nn.Identity()
        calls = []
        def base(x, **kw):
            return proj(x)
        def accelerated(*a, **kw):
            calls.append(True)
            return base(*a, **kw)
        block = Obj(cross_attn=Obj(context_dim=1, v_proj=proj), forward=base)
        model = Obj(blocks=[block])
        class DenoisePass:
            blocks, cached, replay = model.blocks, True, False
            def run(self, prev, apply, params):
                with patch.object(block, "forward", accelerated):
                    return apply(params["c"]["c_crossattn"])
        native = partial(DenoisePass().run, None)
        opts = {"model_function_wrapper": native}
        session = Session.__new__(Session)
        session.thread = threading.get_ident()
        session.p = Obj(sd_model=Obj(forge_objects=Obj(unet=Obj(model_options=opts))))
        session.snap = True
        def sample(x):
            session.block(None, (), {"transformer_options": {}})
            self.assertEqual(block.forward(x, transformer_options={}).item(), 3)
            self.assertEqual(calls, [])
            session.rows = set()
            options = {"cond_indices": [], "cond_or_uncond": [1]}
            session.block(None, (), {"transformer_options": options})
            self.assertEqual(block.forward(x, transformer_options=options).item(), -3)
            self.assertEqual(calls, [True])
            raise RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"), ExitStack() as stack:
            session.native_signs(stack, model)
            opts["model_function_wrapper"](sample, {"c":{"c_crossattn":torch.tensor([[[[3.,-1.]]]])}})
        self.assertIs(opts["model_function_wrapper"], native)
        self.assertIs(block.forward, base)
        self.assertIsNone(session.signs)
        self.assertFalse(proj._forward_hooks)
        for unknown in (object(), partial(DenoisePass().run, object())):
            opts["model_function_wrapper"] = unknown
            with self.assertRaises(ValueError), ExitStack() as stack:
                session.native_signs(stack, model)

    def test_native_cleanup_on_error(self):
        proj = torch.nn.Identity()
        model = Obj(blocks=[Obj(cross_attn=Obj(context_dim=1, v_proj=proj))])
        class DenoisePass:
            blocks = model.blocks
            def run(self, apply, params):
                return apply(params["c"]["c_crossattn"])
        original = partial(DenoisePass().run)
        options = {"model_function_wrapper": original}
        session = Session.__new__(Session)
        session.thread = threading.get_ident()
        session.p = Obj(sd_model=Obj(forge_objects=Obj(unet=Obj(model_options=options))))
        def check(x):
            self.assertEqual(proj(torch.cat((x,x))).flatten().tolist(), [-3.,3.])
            raise RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"), ExitStack() as stack:
            session.native_signs(stack, model)
            options["model_function_wrapper"](check, {"c":{"c_crossattn":torch.tensor([[[[3.,-1.]]]])}})
        self.assertIsNone(session.signs)
        self.assertIs(options["model_function_wrapper"],original)
        self.assertFalse(proj._forward_hooks)
