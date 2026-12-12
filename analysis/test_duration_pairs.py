import unittest
from duration_pairs import difference, mixed_groups


class DurationPairsTest(unittest.TestCase):
    def test_duration_identity(self):
        item=dict(done=True, tokens=3, prompt=12, engine_first=3, visible_total=13)
        route=dict(server_us=100,replica="main")
        token=dict(token_times_us=[103,104,111],prompt_tokens=12)
        self.assertEqual(difference(item,route,token),
                         dict(total=13,core=11,first=3,decode=8,outside=2,route=100,replica="main"))
        for times in ([103,110,108],[103,107],[103,103,103,103]):
            with self.subTest(times=times),self.assertRaises(ValueError):
                difference(item,route,dict(token,token_times_us=times))

    def test_boundary_and_no_duplicate_ids(self):
        data=[]
        for i in range(96):
            row=dict(scope="supplementary",profile="mixed",parent="heldout-x-A1-t1-mixed",
                     child="heldout-x-B-t1-mixed",manifest_sha256="m",request_id=str(i),
                     prompt=2048 if i<84 else 2049,output=21,after_group="main")
            for k in ("total","core","outside","first","decode"):
                row[k+"_saved_us"]=2
                row[f"parent_{k}_us"]=i+2
                row[f"child_{k}_us"]=i
            data.append(row)
        groups=mixed_groups(data)
        self.assertEqual([r["n"] for r in groups],[96,84,12])
        self.assertEqual(groups[-1]["child_total_p95_us"],95)
        data[0]["request_id"]="1"
        with self.assertRaises(ValueError):
            mixed_groups(data)
