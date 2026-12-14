"""Readiness is restricted to PP2 on the verified grid. Isolate proof and service reuse."""
from pathlib import Path
from unittest import TestCase
from design import case,engine
from design import route_id
from unittest.mock import patch
import os
import pp_ready

def command(layout,label):
    return engine(layout,case(label,"screen"),list('01' if layout=="pp2" else '012345'),Path("SAME"))

class TestReadyPlan(TestCase):
    def test_native_grid(self):
        self.assertEqual(command("ep6","B"),command("ep6","M+J"))
        m,e=command("pp2","M")
        j,b=command("pp2","M+J")
        self.assertEqual(m,j)
        self.assertNotEqual(b,e)
        self.assertEqual(b,{**e,"B1_PP_READY":"1"})
        self.assertNotIn("B1_PP_READY",command("pp2","B")[1])
        self.assertEqual(b["B1_PP_TRANSPORT"],"off")
        self.assertEqual(command("pp2","M+J+S+Ctrace")[1]["B1_PP_READY_TRACE"],"1")
    def test_invalid(self):
        for k in ("J","J+G","M+J+K","M+J+C","M+J+Cvalid","M+J+A","M+J+E","M+J+T","M+J+P",
                  "M+J+N+Ctrace","M+J+Ctrace","M+J+S","M+J+R+S+Ctrace","M+J+J"):
            with self.assertRaises(ValueError):case(k,"screen")
        with self.assertRaises(ValueError):case("M+J+S+Ctrace","long")
    def test_identity(self):
        def key(label):return route_id("x",case(label,"screen",True),"pp2")
        self.assertNotEqual(key("M+J"),key("M"))
        self.assertEqual(key("M+J"),key("M+J+Rprobe"))
        self.assertEqual(key("M+J"),key("M+J+R"))
        self.assertEqual(case("M+J","long",True)["route"],"off")
        self.assertEqual(case("M+J","screen")["route"],"fixed")
    def test_hooks(self):
        with patch.dict(os.environ,MOE_LAYOUT="pp2",MOE_PP_MODE="native",B1_PP_TRANSPORT="off"):
            d={pp_ready.MODEL:[("a","b")]}
            pp_ready.install(d)
            self.assertEqual(d[pp_ready.MODEL][0],("a","b"))
            self.assertEqual(len(d[pp_ready.PP]),8)
            with self.assertRaises(ValueError):pp_ready.install(d)
        with patch.dict(os.environ,MOE_LAYOUT="ep6",MOE_PP_MODE="native",B1_PP_TRANSPORT="off"):
            with self.assertRaises(ValueError):pp_ready.install({})
