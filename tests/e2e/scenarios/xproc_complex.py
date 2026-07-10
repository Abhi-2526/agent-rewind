import sys, os, warnings; warnings.simplefilter("ignore")
import rewind, complex_agent as CA, scen_complex as S
from rewind.integrations import patch_openai
mode, path = sys.argv[1], sys.argv[2]
u = patch_openai()
try:
    srv = CA.RouterServer()
    if mode == "replay": srv.poisoned = True
    ctx = rewind.record(path) if mode == "record" else rewind.replay(path)
    with ctx:
        out = S.run(srv)
    print(f"{mode} OK hashseed={os.environ.get('PYTHONHASHSEED')} winner={out.winner} livecalls={srv.calls}")
finally:
    u()
