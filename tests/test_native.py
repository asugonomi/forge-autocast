import threading
import unittest
from contextlib import ExitStack
from functools import partial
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
