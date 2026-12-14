from pathlib import Path
import os
import unittest
from unittest.mock import patch
from design import engine,case
from design import route_id
import ep_reduce as L
import ep_timing as T

def cmd(g,name):
    return engine(g,case(name,"screen"),list("01" if g=="pp2" else "012345"),Path("x"))

class TestDepth(unittest.TestCase):
    def test_no_profiler(self):
        for k in ("B","F","E","L","M","E+L","M+E+L","K"):
            for g in ("pp2","ep6"):
                argv,env=cmd(g,k)
                self.assertFalse(any("nsys" in a for a in argv))
                self.assertTrue({"B1_EP_TIMING","MOE_PP_STAGE_DIR","B1_PP_NODES"}.isdisjoint(env))
    def test_scope(self):
        self.assertEqual(cmd("pp2","L"),cmd("pp2","B"))
        self.assertEqual(cmd("ep6","N+Ctrace"),cmd("ep6","B"))
        self.assertNotIn("B1_EP_PACK",cmd("ep6","L")[1])
        self.assertNotIn("B1_P_COLLECTIVES",cmd("ep6","L+Pprobe")[1])
        e=cmd("ep6","E+L+EPtrace")[1]
        for k in ("B1_EP_TIMING","B1_EP_PACK","B1_EP_REDUCE"):
            self.assertEqual(e[k],"1")
        self.assertTrue(cmd("pp2","N+Ctrace")[0][0].endswith("/nsys"))
        self.assertFalse(cmd("pp2","M+S+Ctrace")[0][0].endswith("/nsys"))
        self.assertEqual(cmd("pp2","S+Ctrace")[1]["MOE_PP_STAGE_DIR"],"x/stages")
    def test_invalid(self):
        for k in ("N","S","EPtrace+Pprobe","EPtrace+M","EPtrace+Ctrace","N+S+Ctrace","N+Ctrace+K"):
            with self.assertRaises(ValueError):
                case(k,"screen")
        for k in ("N+Ctrace","EPtrace","L+EPtrace"):
            with self.assertRaises(ValueError):
                case(k,"screen",live=True)
            with self.assertRaises(ValueError):
                case(k,"long")
    def test_hooks(self):
        with patch.dict(os.environ,MOE_LAYOUT="ep6",B1_EP_REDUCE="1",B1_EP_TIMING="1",B1_P_COLLECTIVES="0"):
            patches={}
            L.install(patches)
            T.install(patches)
            self.assertEqual(len(patches),3)
    def test_new_identity(self):
        def rid(k):
            return route_id("a",case(k,"screen"),"pp2")
        self.assertEqual(rid("M+E+L+Rprobe"),rid("L+M+R+E"))
        self.assertNotEqual(rid("M+E+Rprobe"),rid("M+E+L+R"))
