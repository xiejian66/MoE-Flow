import unittest

if __package__:
    from .build_overview import attach_mixed
else:
    from build_overview import attach_mixed


def sample():
    content={"data":[dict(v=v,profile="mixed",id=v,ok=5,n=5,manifest="hash") for v in ("A1","B")]}
    items=[]
    for bucket,n in (("all",5),("short",3),("long",2)):
        row=dict(parent="A1",child="B",manifest_sha256="hash",bucket=bucket,n=n,
                 main=n,aux=0,output_tokens=5*n,total_earlier=n,core_earlier=n)
        for k,value in dict(total=9,core=5,outside=4,first=1,decode=4).items():
            row[k+"_mean_saved_us"]=value*1e6
            row[f"parent_{k}_p95_us"]=2*value*1e6
            row[f"child_{k}_p95_us"]=value*1e6
        items.append(row)
    return content,items


class MixedTest(unittest.TestCase):
    def test_complete(self):
        content,items=sample()
        attach_mixed(content,items)
        self.assertEqual(content["mixed"]["long"]["total_tail"],[18.,9.])

    def test_withhold_missing_data(self):
        content,items=sample()
        content["data"][1]["ok"]=4
        attach_mixed(content,items)
        self.assertNotIn("mixed",content)

    def test_bad_partition_and_bad_intervals(self):
        for field in ("manifest_sha256","main","n","output_tokens","decode_mean_saved_us"):
            content,items=sample()
            items[2][field]=0
            with self.subTest(field=field),self.assertRaises(ValueError):
                attach_mixed(content,items)
