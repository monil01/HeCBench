#!/usr/bin/env python3
"""Extra native compiler/runtime checks; all artifacts stay in supplied logs."""
import argparse
from pathlib import Path
from verify import BASE, compare, compare_raw, run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", required=True, type=Path)
    args = parser.parse_args()
    logs = args.log_dir.resolve()
    run(["g++", "-std=c++17", "-Wall", "-Wextra", "-DVERIFY", "-O1", "-g", "-fsanitize=address,undefined",
         "-fno-omit-frame-pointer", "main.cpp", "-o", "main-sanitize"], logs / "sanitizer-build.log")
    evidence = []
    for name, data, count in [("dataset", BASE / "graph.csv", 3), ("wide", logs / "wide.csv", 100),
                              ("chain", logs / "chain.csv", 100), ("filter-tie", logs / "filter-tie.csv", 100)]:
        output = logs / ("sanitizer-" + name + ".csv")
        raw = logs / ("sanitizer-" + name + "-raw.csv")
        run(["./main-sanitize", str(data), str(count), str(output)], logs / ("sanitizer-" + name + ".log"), raw=raw)
        expected = logs / ("dataset-smoke-oracle.csv" if name == "dataset" else name + "-wrap-oracle.csv")
        expectedraw = logs / ("dataset-smoke-oracle-raw.csv" if name == "dataset" else name + "-wrap-oracle-raw.csv")
        values, error = compare(output, expected)
        exact = compare_raw(raw, expectedraw)
        evidence.append(f"ASan/UBSan {name}: exit 0, {values} values, max_abs_error={error}, {exact} exact counters")
    driver = logs / "cmake-driver"
    driver.mkdir(exist_ok=True)
    (driver / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.16)\nproject(graphB_serial_validation LANGUAGES CXX)\n'
        f'add_subdirectory("{BASE}" graphB-serial)\n'
        'target_compile_definitions(graphB+-serial PRIVATE VERIFY)\n')
    run(["cmake", "-S", str(driver), "-B", str(logs / "cmake-build")], logs / "cmake-configure.log")
    run(["cmake", "--build", str(logs / "cmake-build")], logs / "cmake-build.log")
    binary = logs / "cmake-build/graphB-serial/graphB+-serial"
    run([str(binary), "graph.csv", "3", str(logs / "cmake-output.csv")], logs / "cmake-run.log", raw=logs / "cmake-raw.csv")
    count, error = compare(logs / "cmake-output.csv", logs / "dataset-smoke-oracle.csv")
    exact = compare_raw(logs / "cmake-raw.csv", logs / "dataset-smoke-oracle-raw.csv")
    evidence.append(f"CMake: build/run exit 0, {count} values, max_abs_error={error}, {exact} exact counters")
    # Dataset helper must validate existing bytes and must be safely repeatable.
    run(["python3", "prepare_data.py"], logs / "dataset-repeat.log")
    evidence.append("Exact DVC dataset revalidated; safe extraction repeated without differing overwrite.")
    (logs / "extra-validation.log").write_text("\n".join(evidence) + "\n")
    print("\n".join(evidence))

if __name__ == "__main__":
    main()
