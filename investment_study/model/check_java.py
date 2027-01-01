"""Compile all Java code of the generated model against AnyLogic's own libraries, without opening the editor.

AnyLogic turns every setting of a block into a small Java method. This script writes the same kind of methods, with the
types the library declares, and runs the Java compiler on them. It finds wrong names and wrong types before the model
is opened in AnyLogic. It does not show that the model behaves as intended: that needs runs.

Needs AnyLogic 8 PLE and a Java compiler (17 or newer).
Usage: python3 investment_study/model/check_java.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import build_alp_investment as m

PLUGINS = Path("/Applications/AnyLogic 8 PLE.app/Contents/Resources/Java/plugins")
LIB = "com.anylogic.libraries.processmodeling"
# AnyLogic's names for the arguments of a method; everything not listed is (agent)
ARGS = {"onSeizeUnit": ["agent", "unit"], "requestChoiceCondition": ["unit", "agent"]}
DOWNTIME_ARGS = ["unit", "task"]


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True)


def _declarations(cls: str, classpath: str) -> tuple[dict, dict]:
    """Methods {name: [(return type, [argument types])]} and fields {name: type} of a library block, from javap."""
    out = _run("javap", "-cp", classpath, f"{LIB}.{cls}")
    if out.returncode:
        sys.exit(out.stderr)
    methods, fields = {}, {}
    for line in out.stdout.splitlines():
        line = line.strip().replace("$", ".")  # javap writes nested types with $, Java code with a dot
        if hit := re.match(r"public (?:abstract )?(\S+(?:<.*?>)?(?:\[\])*) (\w+)\((.*?)\);", line):
            args = [a for a in re.split(r",\s*(?![^<]*>)", hit[3]) if a]
            methods.setdefault(hit[2], []).append((hit[1], args))
        elif hit := re.match(r"public (\S+(?:<.*?>)?(?:\[\])*) (\w+);", line):
            fields[hit[2]] = hit[1]
    return methods, fields


def _block_methods(block: str, cls: str, t: str, values: dict, classpath: str) -> list:
    """One Java method per setting, as AnyLogic writes them: `<type> _value = <code>; return _value;`."""
    methods, fields = _declarations(cls, classpath)
    lines = []
    for name, (_, java, _) in values.items():
        self_arg = f"{LIB}.{cls}<{t}> self"
        if name in methods:  # evaluated per order or unit (the shortest version has no time unit argument)
            ret, types = min(methods[name], key=lambda v: len(v[1]))
            names = DOWNTIME_ARGS if cls == "Downtime" else ARGS.get(name, ["agent", "extra"])
            args = ", ".join([self_arg] + [f"{re.sub(r'^T$', t, a)} {n}" for a, n in zip(types, names)])
        elif name in fields:  # fixed when the block is created
            ret, args = fields[name], self_arg
        else:
            sys.exit(f"{block}: the library has no setting {name}")
        ret = "void" if ret == "void" else re.sub(r"\bT\b", t, ret)
        body = f"{java}" if ret == "void" else f"{ret} _value = {java}; return _value;"
        lines.append(f"  {ret} _{block}_{name}({args}) {{\n    {body}\n  }}")
    return lines


def java_sources(classpath: str) -> dict:
    order = "\n".join(f"  public {t} {n} = {v};" for n, t, v in m.ORDER_VARIABLES)
    body = [f"  public {t} {n} = {d};" for n, t, d, *_ in m.INPUTS]
    body += [f"  public {t} {n} = {init};" for n, t, init in m.VARIABLES]
    blocks = ([(n, c, "Order", v) for n, c, v in m.FLOW] + [(n, "ResourcePool", "Agent", v) for n, v in m.POOLS]
              + [(n, "Downtime", "IMaintenanceable", v) for n, v in m.DOWNTIMES])
    for name, action in m.EVENTS:
        body.append(f"  public EventTimeout {name};\n  void _{name}_action() {{\n{action}\n  }}")
    for name, cls, t, values in blocks:
        body.append(f"  public {LIB}.{cls}<{t}> {name};")
        body += _block_methods(name, cls, t, values, classpath)
    for name, ret, args, java in m.FUNCTIONS:
        body.append(f"  {ret} {name}({', '.join(f'{t} {n}' for n, t in args)}) {{\n{java}\n  }}")
    body.append(f"  void startup() {{\n{m.STARTUP}\n  }}")

    boxed = {"double": "Double", "int": "Integer"}  # the observation code holds single numbers in boxed types
    obs = "\n".join(f"    {boxed.get(t, t)} {n} = {java};" for n, t, java in m.OBS)
    cfg = "\n".join(f"    root.{n} = {n};" for n, *_ in m.INPUTS)
    cfg_args = ", ".join(f"{t} {n}" for n, t, *_ in m.INPUTS)
    head = f"package {m.PKG};\nimport com.anylogic.engine.*;\nimport {LIB}.*;\n"
    return {
        "Order": f"{head}public class Order extends Agent {{\n{order}\n}}\n",
        "Main": f"{head}public class Main extends Agent {{\n" + "\n".join(body) + "\n}\n",
        "RLExperiment": (f"{head}class RLExperiment {{\n  static void observe(Main root) {{\n{obs}\n  }}\n"
                         f"  static void configure(Main root, {cfg_args}) {{\n{cfg}\n  }}\n}}\n"),
    }


def main() -> None:
    jars = [p for pattern in ("com.anylogic.process_modeling_library_*/lib/*.jar", "com.anylogic.engine*/**/*.jar",
                              "com.anylogic.engine*.jar") for p in PLUGINS.glob(pattern)]
    if not jars:
        sys.exit(f"AnyLogic's libraries not found under {PLUGINS}")
    classpath = ":".join(map(str, jars))
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for name, source in java_sources(classpath).items():
            files.append(str(Path(tmp, f"{name}.java")))
            Path(files[-1]).write_text(source, encoding="utf-8")
        res = _run("javac", "-nowarn", "-proc:none", "-d", tmp, "-cp", classpath, *files)
        errors = [line for line in res.stderr.splitlines() if not line.startswith(("Note:", "warning:"))]
        print("\n".join(errors))
    print("Java check:", "FAILED" if res.returncode else f"passed ({len(m.FLOW) + len(m.POOLS) + len(m.DOWNTIMES)} blocks, "
          f"{len(m.FUNCTIONS)} functions, {len(m.INPUTS)} inputs, {len(m.OBS)} outputs)")
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
