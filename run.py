# -*- coding: utf-8 -*-
"""
一键管理所有服务
================
python run.py start     → 启动全部（机器人 + 控制台）
python run.py stop      → 停止全部
python run.py restart   → 重启全部
python run.py status    → 查看状态
"""

import sys
import os
import subprocess
import time
import json

ROOT = os.path.dirname(os.path.abspath(__file__))

SERVICES = {
    "dashboard": {
        "cmd": [sys.executable, "-m", "streamlit", "run", "dashboard.py",
                "--server.port", "8502", "--server.headless", "true"],
        "cwd": ROOT,
        "pid_file": ".pid_dashboard",
    },
    "bot": {
        "cmd": [sys.executable, "-u", os.path.join("src", "feishu_bot.py")],
        "cwd": ROOT,
        "pid_file": ".pid_bot",
    },
}


def get_pids():
    """列出所有相关 Python 进程。"""
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, shell=True,
        )
        pids = []
        for line in result.stdout.strip().split("\n"):
            if 'python' in line.lower():
                parts = line.replace('"', '').split(",")
                if len(parts) >= 2:
                    pids.append(parts[1].strip())
        return pids
    except Exception:
        return []


def kill_ours():
    """杀掉所有在 stock_stategy 目录运行的 Python 进程。"""
    try:
        # 用 wmic 找到工作目录匹配的 python 进程
        result = subprocess.run(
            ['wmic', 'process', 'where', 'name="python.exe"',
             'get', 'ProcessId,CommandLine', '/format:csv'],
            capture_output=True, text=True, shell=True, timeout=10,
        )
        killed = 0
        for line in result.stdout.strip().split("\n"):
            if "stock_stategy" in line or "stock_strategy" in line:
                parts = line.split(",")
                pid = parts[-1].strip() if len(parts) > 1 else ""
                if pid.isdigit():
                    try:
                        subprocess.run(["taskkill", "/F", "/PID", pid],
                                       capture_output=True, shell=True)
                        killed += 1
                    except Exception:
                        pass
        return killed
    except Exception:
        return 0


def start_service(name, cfg):
    """启动单个服务（后台）。"""
    pid_file = os.path.join(ROOT, cfg["pid_file"])
    log_file = os.path.join(ROOT, f".log_{name}")

    with open(log_file, "w") as lf:
        proc = subprocess.Popen(
            cfg["cmd"], cwd=cfg["cwd"],
            stdout=lf, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )

    with open(pid_file, "w") as f:
        f.write(str(proc.pid))

    return proc.pid


def stop_service(name, cfg):
    """停止单个服务。"""
    pid_file = os.path.join(ROOT, cfg["pid_file"])
    if os.path.exists(pid_file):
        with open(pid_file) as f:
            pid = f.read().strip()
        try:
            subprocess.run(["taskkill", "/F", "/PID", pid],
                           capture_output=True)
        except Exception:
            pass
        os.remove(pid_file)


def is_pid_alive(pid: str) -> bool:
    if not pid or not pid.isdigit():
        return False
    if sys.platform == "win32":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True,
        )
        return pid in result.stdout
    return os.path.exists(f"/proc/{pid}")


def cmd_start():
    kill_ours()
    time.sleep(1)

    for name, cfg in SERVICES.items():
        pid = start_service(name, cfg)
        print(f"  [{name}] PID={pid}  started")

    print()
    print("  Dashboard : http://localhost:8502")
    print("  Bot       : Feishu polling + market radar")
    print()
    print("  Logs: .log_dashboard  .log_bot")


def cmd_stop():
    for name, cfg in SERVICES.items():
        stop_service(name, cfg)
    kill_ours()
    print("  All stopped.")


def cmd_restart():
    cmd_stop()
    time.sleep(1)
    cmd_start()


def cmd_status():
    for name, cfg in SERVICES.items():
        pid_file = os.path.join(ROOT, cfg["pid_file"])
        if os.path.exists(pid_file):
            with open(pid_file) as f:
                pid = f.read().strip()
            alive = is_pid_alive(pid)
            print(f"  [{name}] PID={pid} {'running' if alive else 'dead'}")
        else:
            print(f"  [{name}] not started")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    print(f"  === {cmd} ===")

    {"start": cmd_start, "stop": cmd_stop,
     "restart": cmd_restart, "status": cmd_status}.get(cmd, cmd_start)()
