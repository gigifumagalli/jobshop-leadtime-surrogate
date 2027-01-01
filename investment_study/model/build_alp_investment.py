"""Generate JobShopInvestment.alp: the shop of part 1 with the inputs an investment study needs.

With the default inputs the model gives the same runs as part 1, order by order (shown by check_model.py). New inputs:

  n_machines, n_testbays, n_bays   more equipment
  n_testers                        own test technicians; 0 = the assembly fitters also test, as in part 1
  test_first                       1 = a fitter who becomes free goes to a waiting test first (only if n_testers = 0,
                                   own technicians have no other work)
  small_may_pass                   1 = an order that needs one fitter may pass a large one that waits for two
  *_factor                         multiplies the process time of one step (0.9 = 10 % faster), not the changeover

New outputs: start time of every step, breakdowns per unit, use of bays and technicians, size of every pool.

Who gives the work to the fitters? Without a rule: AnyLogic's pool `crew`, exactly as in part 1. With one of the two
rules: the functions askForFitter, nextOrder, startWork and workDone below. Every order that needs a fitter waits in
one list, and nextOrder decides who starts. The pool could not do this: with a priority or a condition it kept idle
fitters from work that was waiting (BUG_LOG B16, B17). A test takes the stand first and asks for a fitter only then.

The XML building blocks come from part 1's generator (simulation/model/build_alp.py), which stays untouched.

Usage: python3 investment_study/model/build_alp_investment.py
       -> investment_study/model/JobShopInvestment/JobShopInvestment.alp
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART1 = HERE.parents[1] / "simulation" / "model" / "build_alp.py"
NAME, PKG, VERSION = "JobShopInvestment", "jobshopinvestment", "investment-3"
OUT = HERE / NAME / f"{NAME}.alp"


def _load_part1():
    """A private copy of part 1's generator module, so that changing its package name affects nothing else."""
    spec = importlib.util.spec_from_file_location("build_alp_part1_copy", PART1)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PKG = PKG  # the connectors refer to blocks by package name
    return module


g = _load_part1()
code, hours, cdata, nid = g.code, g.hours, g.cdata, g.nid

# ---------------------------------------------------------------- inputs (name, type, default, min, max)
# Part 1's nine inputs with their defaults; only the sliders for demand are wider
INPUTS = [(n, t, d, lo, 8.0 if n == "demand_per_day" else hi) for n, t, d, lo, hi in g.INPUTS] + [
    ("n_machines", "int", "2", 2, 3),
    ("n_testbays", "int", "1", 1, 2),
    ("n_bays", "int", "4", 4, 6),
    ("n_testers", "int", "0", 0, 2),
    ("test_first", "int", "0", 0, 1),
    ("small_may_pass", "int", "0", 0, 1),
    ("machining_factor", "double", "1.0", 0.5, 1.5),
    ("assembly_factor", "double", "1.0", 0.5, 1.5),
    ("test_factor", "double", "1.0", 0.5, 1.5),
]

# ---------------------------------------------------------------- Java snippets
# The pools take their size from the inputs directly. As in part 1 it is set again at the start: no effect if it is right.
STARTUP = g.STARTUP + """
machines.set_capacity(n_machines);
testBay.set_capacity(n_testbays);
assemblyBays.set_capacity(n_bays);
testers.set_capacity(Math.max(1, n_testers));"""

# Java conditions: do our own functions give work to the fitters, and do they also do it for the tests?
OWN = "(small_may_pass == 1 || (test_first == 1 && n_testers == 0))"
OWN_TEST = f"({OWN} && n_testers == 0)"
# The pools that give the workers. Used when seizing and when releasing, so both always agree. With our own functions an
# order takes a unit of `freePass` instead, a pool that never runs out, and the fitters are counted in fittersBusy.
ASSEMBLY_WORKER = f"{OWN} ? freePass : crew"
TEST_WORKER = f"{OWN_TEST} ? freePass : (n_testers > 0 ? testers : crew)"

_CHANGED = {
    "machiningTime": "return tri(new double[]{6, 8, 12}[o.family]) * machining_factor + o.setupH;",
    "subAssemblyTime": "return tri(new double[]{8, 10, 15}[o.family]) * assembly_factor;",
    "testTime": "return tri(new double[]{3.5, 4.5, 6.5}[o.family]) * test_factor;",
}
_NEW_IN_RECORD_SHIP = """
machiningStarts.add(o.tMachining);
assemblyStarts.add(o.tAssembly);
testStarts.add(o.tTest);"""

FUNCTIONS = []
for _name, _ret, _args, _body in g.FUNCTIONS:
    _body = _CHANGED.get(_name, _body)
    if _name == "recordShip":
        _body += _NEW_IN_RECORD_SHIP
    FUNCTIONS.append((_name, _ret, _args, _body))
FUNCTIONS += [
    ("askForFitter", "double", [("o", "Order"), ("isTest", "boolean")], """// the order waits inside its Delay block until startWork sets the real time; 1,000,000 h = never by itself
o.isTest = isTest;
o.fitters = !isTest && o.family == 2 ? 2 : 1;
if (!waitingForFitter.contains(o)) waitingForFitter.add(o);
giveWork.restart(0.000001, HOUR);  // a moment later, when everything else of this instant has happened
return 1000000;"""),
    ("nextOrder", "Order", [], """// the order that starts next, or null; the list is in order of arrival
int free = crew_size - fittersBusy;
if (test_first == 1 && free > 0)
  for (Order o : waitingForFitter) if (o.isTest) return o;
for (Order o : waitingForFitter) {
  if (o.fitters <= free) return o;
  if (small_may_pass == 0) return null;  // a large order that waits for its second fitter holds up the others
}
return null;"""),
    ("startWork", "void", [], """Order o;
while ((o = nextOrder()) != null) {
  waitingForFitter.remove(o);
  countFitterHours();
  fittersBusy += o.fitters;
  double hours = o.isTest ? testTime(o) : subAssemblyTime(o);
  if (o.isTest) o.tTest = time(); else o.tAssembly = time();
  Delay<Order> block = o.isTest ? test : subAssembly;
  block.reduceDelay(o, block.getRemainingTime(o) - hours);
}"""),
    ("workDone", "void", [("o", "Order")], """countFitterHours();
fittersBusy -= o.fitters;
giveWork.restart(0.000001, HOUR);"""),
    ("countFitterHours", "void", [], """fitterHours += fittersBusy * (time() - lastCount);
lastCount = time();"""),
    ("fitterUse", "double", [], f"""if (!{OWN}) return crew.utilization();
// only reads: it can be called from outside while the model runs
return time() > 0 ? (fitterHours + fittersBusy * (time() - lastCount)) / (crew_size * time()) : 0;"""),
    ("countBreakdown", "void", [("counts", "java.util.Map<Object, Double>"), ("unit", "Object")],
     "counts.merge(unit, 1.0, Double::sum);"),
    ("valuesOf", "double[]", [("counts", "java.util.Map<Object, Double>")], """double[] r = new double[counts.size()];
int i = 0;
for (Double v : counts.values()) r[i++] = v;
return r;"""),
]

_DOUBLES, _COUNTS = "java.util.ArrayList<Double>", "java.util.LinkedHashMap<Object, Double>"
VARIABLES = g.VARIABLES + [
    ("machiningStarts", _DOUBLES, f"new {_DOUBLES}()"),
    ("assemblyStarts", _DOUBLES, f"new {_DOUBLES}()"),
    ("testStarts", _DOUBLES, f"new {_DOUBLES}()"),
    ("machineBreakdowns", _COUNTS, f"new {_COUNTS}()"),
    ("testbayBreakdowns", _COUNTS, f"new {_COUNTS}()"),
    ("waitingForFitter", "java.util.ArrayList<Order>", "new java.util.ArrayList<Order>()"),
    ("fittersBusy", "int", "0"),
    ("fitterHours", "double", "0"),
    ("lastCount", "double", "0"),
]
ORDER_VARIABLES = [("family", "int", "0"), ("tArrival", "double", "0"), ("setupH", "double", "0"),
                   ("tMachining", "double", "0"), ("tAssembly", "double", "0"), ("tTest", "double", "0"),
                   ("isTest", "boolean", "false"), ("fitters", "int", "0")]

# ---------------------------------------------------------------- flowchart: part 1's blocks plus these settings
EXTRA = {
    "machining": {"onEnter": code("agent.tMachining = time();")},
    "seizeCrew": {"resourcePool": code(ASSEMBLY_WORKER)},
    "subAssembly": {"delayTime": hours(f"{OWN} ? askForFitter(agent, false) : subAssemblyTime(agent)"),
                    "onEnter": code("agent.tAssembly = time();"),  # with a rule, startWork writes the real start later
                    "onAtExit": code(f"if ({OWN}) workDone(agent);")},
    "releaseCrew": {"resources": code(f"{{ {ASSEMBLY_WORKER} }}")},
    "seizeTest": {"resourceSets": code(f"{{ {{ testBay, {TEST_WORKER} }} }}")},
    "test": {"delayTime": hours(f"{OWN_TEST} ? askForFitter(agent, true) : testTime(agent)"),
             "onEnter": code("agent.tTest = time();"),
             "onAtExit": code(f"if ({OWN_TEST}) workDone(agent);")},
    "releaseTest": {"resources": code(f"{{ testBay, {TEST_WORKER} }}")},
}
FLOW = [(name, cls, {**values, **EXTRA.get(name, {})}) for name, cls, values in g.FLOW]
EVENTS = [("giveWork", "startWork();")]  # started by the functions above, never by itself

_POOL_CHANGES = {
    "machines": {"capacity": code("n_machines")},
    "assemblyBays": {"capacity": code("n_bays")},
    "testBay": {"capacity": code("n_testbays")},
}
POOLS = [(name, {**values, **_POOL_CHANGES.get(name, {})}) for name, values in g.POOLS] + [
    ("testers", {"capacity": code("Math.max(1, n_testers)")}),  # without technicians the pool exists but is never used
    ("freePass", {"capacity": code("1000")}),  # see ASSEMBLY_WORKER
]
_COUNTS_OF = {"machiningFailure": "machineBreakdowns", "testBayFailure": "testbayBreakdowns"}
DOWNTIMES = [(name, {
    "activityType": code("self.ACTIVITY_FAILURE"),
    "totalTimeToOccurrence": hours(f"exponential(1.0 / {mtbf})"),
    "taskDuration": hours(f"exponential(1.0 / {mttr})"),
    "priority": code("100"),
    "mayPreempt": code("false"),
    "onStart": code(f"countBreakdown({_COUNTS_OF[name]}, unit);"),
}) for name, mtbf, mttr in g.DOWNTIMES]

# ---------------------------------------------------------------- outputs (RL observation)
OBS = [(n, t, "root.fitterUse()" if n == "util_crew" else java) for n, t, java in g.OBS] + [
    ("util_bays", "double", "root.assemblyBays.utilization()"),
    ("util_testers", "double", "root.n_testers > 0 ? root.testers.utilization() : 0.0"),
    ("machining_start_h", "double[]", "root.toArr(root.machiningStarts)"),
    ("assembly_start_h", "double[]", "root.toArr(root.assemblyStarts)"),
    ("test_start_h", "double[]", "root.toArr(root.testStarts)"),
    ("machine_breakdowns", "double[]", "root.valuesOf(root.machineBreakdowns)"),  # one number per unit that broke down
    ("testbay_breakdowns", "double[]", "root.valuesOf(root.testbayBreakdowns)"),
    ("size_machines", "double", "(double) root.machines.size()"),  # real pool sizes: was every input applied?
    ("size_testbays", "double", "(double) root.testBay.size()"),
    ("size_bays", "double", "(double) root.assemblyBays.size()"),
    ("size_crew", "double", "(double) root.crew.size()"),
    ("size_testers", "double", "root.n_testers > 0 ? (double) root.testers.size() : 0.0"),
    ("model_version", "String", f'"{VERSION}"'),
]


def event(name: str, action: str, x: int, y: int) -> str:
    """An AnyLogic event that only our own code starts (format as in AnyLogic's example models)."""
    def value(tag: str, number: int, unit: str = "HOUR", kind: str = "TimeUnits") -> str:
        return (f"\t\t\t\t\t\t<{tag} Class=\"CodeUnitValue\">\n\t\t\t\t\t\t\t<Code>{cdata(str(number))}</Code>\n"
                f"\t\t\t\t\t\t\t<Unit Class=\"{kind}\">{cdata(unit)}</Unit>\n\t\t\t\t\t\t</{tag}>")
    return f"""\t\t\t\t<Event>
					<Id>{nid()}</Id>
					<Name>{cdata(name)}</Name>
					<X>{x}</X><Y>{y}</Y>
					<Label><X>10</X><Y>0</Y></Label>
					<PublicFlag>false</PublicFlag>
					<PresentationFlag>true</PresentationFlag>
					<ShowLabel>true</ShowLabel>
					<Properties TriggerType="timeout" Mode="userControls">
{value("Timeout", 1)}
{value("Rate", 1, "PER_HOUR", "RateUnits")}
						<OccurrenceAtTime>true</OccurrenceAtTime>
						<OccurrenceDate>1796716800000</OccurrenceDate>
{value("OccurrenceTime", 0)}
{value("RecurrenceCode", 1)}
						<Condition><![CDATA[false]]></Condition>
					</Properties>
					<Action>{cdata(action)}</Action>
				</Event>"""


def _fields(tag: str, items: list) -> str:
    return "\n".join(f"\t\t\t<{tag}>\n\t\t\t\t<Name>{cdata(n)}</Name>\n\t\t\t\t<Type>{cdata(t)}</Type>\n\t\t\t</{tag}>"
                     for n, t, *_ in items)


def build() -> str:
    g._next_id[0] = g.ID_BASE  # restart the IDs: same input -> identical file
    main_id, order_id = nid(), nid()
    main_level, order_level = nid(), nid()

    pos = [(name, cls, g.X0 + i * g.DX, g.Y_FLOW) for i, (name, cls, _) in enumerate(FLOW)]
    blocks = [g.embedded(name, cls, x, y, values, "Order") for (name, cls, x, y), (_, _, values) in zip(pos, FLOW)]
    conns = [g.connector(i, pos[i], pos[i + 1]) for i in range(len(pos) - 1)]
    for j, (name, values) in enumerate(POOLS):
        blocks.append(g.embedded(name, "ResourcePool", g.X0 + 60 + j * 140, g.Y_FLOW + 140, values, None))
    for j, (name, values) in enumerate(DOWNTIMES):
        blocks.append(g.embedded(name, "Downtime", g.X0 + 60 + j * 560, g.Y_FLOW + 240, values, None))

    # Part 1's nine inputs on the left as before; the new ones, variables and functions above the flowchart
    params = [g.parameter(n, t, d, lo, hi, 60 + 200 * (k // 9), 40 + 25 * (k % 9))
              for k, (n, t, d, lo, hi) in enumerate(INPUTS)]
    variables = [g.variable(n, t, init, 480 + 1300 * (k // 10), 40 + 25 * (k % 10)) for k, (n, t, init) in enumerate(VARIABLES)]
    events = [event(n, action, 1060, 40 + 25 * k) for k, (n, action) in enumerate(EVENTS)]
    funcs = [g.function(n, r, a, b, 700 + 180 * (k // 9), 40 + 25 * (k % 9))
             for k, (n, r, a, b) in enumerate(FUNCTIONS)]
    main = (g.agent_header(main_id, "Main", STARTUP) + f"\n\t\t\t<CurrentLevel>{main_level}</CurrentLevel>"
            + "\n\t\t\t<Variables>\n" + "\n".join(params + variables) + "\n\t\t\t</Variables>"
            + "\n\t\t\t<Connectors>\n" + "\n".join(conns) + "\n\t\t\t</Connectors>"
            + "\n\t\t\t<Events>\n" + "\n".join(events) + "\n\t\t\t</Events>"
            + "\n\t\t\t<Functions>\n" + "\n".join(funcs) + "\n\t\t\t</Functions>"
            + "\n\n\t\t\t<EmbeddedObjects>\n" + "\n".join(blocks) + "\n\t\t\t</EmbeddedObjects>\n\n"
            + g.level(main_level) + "\n\n\t\t</ActiveObjectClass>")

    order_vars = [g.variable(n, t, init, 50, 50 + 25 * k) for k, (n, t, init) in enumerate(ORDER_VARIABLES)]
    order = (g.agent_header(order_id, "Order") + f"\n\t\t\t<CurrentLevel>{order_level}</CurrentLevel>"
             + "\n\t\t\t<Variables>\n" + "\n".join(order_vars) + "\n\t\t\t</Variables>\n\n"
             + g.level(order_level) + "\n\n\t\t</ActiveObjectClass>")

    head = f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
*************************************************
	         AnyLogic Project File
*************************************************
-->
<AnyLogicWorkspace WorkspaceVersion="1.9" AnyLogicVersion="8.9.10.202609221911" AlpVersion="8.9.10">
<Model>
	<Id>{nid()}</Id>
	<Name>{cdata(NAME)}</Name>
	<EngineVersion>6</EngineVersion>
	<JavaPackageName>{cdata(PKG)}</JavaPackageName>
	<ModelTimeUnit><![CDATA[Hour]]></ModelTimeUnit>
	<Folders>
	</Folders>
	<ActiveObjectClasses>
		<!--   =========   Active Object Class   ========  -->
{main}
		<!--   =========   Active Object Class   ========  -->
{order}
	</ActiveObjectClasses>
"""
    tail = PART1.with_name("alp_tail_template.xml").read_text(encoding="utf-8")
    tail = tail.replace("JobShop : Simulation", f"{NAME} : Simulation").replace("<![CDATA[JobShop]]>", cdata(NAME))
    tail = tail.replace("@MAIN_ID@", str(main_id))
    for k in range(1, 7):
        tail = tail.replace(f"@ID{k}@", str(nid()))
    tail = (tail.replace("@CFG_FIELDS@", _fields("ConfigurationField", INPUTS))
            .replace("@CFG_CODE@", "\n".join(f"root.{n} = {n};" for n, *_ in INPUTS))
            .replace("@OBS_FIELDS@", _fields("ObservationField", OBS))
            .replace("@OBS_CODE@", "\n".join(f"{n} = {expr};" for n, _, expr in OBS)))
    return head + tail


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size, "bytes")
