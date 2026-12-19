"""Convert the log of the interrupted run of r3_psd_kernel.py (ER5 complete; ER3m sigma 4 only) to JSON.
The run was stopped for time after these lines; r3_psd_kernel.py now writes its JSON after every step."""
import ast, json, os, re
H = os.path.dirname(os.path.abspath(__file__))
out = {}
for line in open(os.path.join(H, "r3_psd_kernel.log")):
    m = re.match(r"(\S+) (\S+) (\{.*\})\s*$", line)
    if m:
        d = ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", m.group(3)))
        out.setdefault(m.group(1), {})[m.group(2)] = d
json.dump(out, open(os.path.join(H, "r3_psd_kernel_from_log.json"), "w"), indent=1)
print(json.dumps(out))
