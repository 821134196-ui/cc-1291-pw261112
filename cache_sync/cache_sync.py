# -*- coding: utf-8 -*-
"""
离线对象缓存原型：合并离线写入与源端变更。

场景设定
--------
源端（对象存储）只保留 *有限* 的删除历史（墓碑有 TTL，变更日志有保留窗口）。
缓存断连期间，本地产生写入；源端可能发生 删除 -> 同名重建 -> 再次更新。
重连后，缓存不能把“当前查不到旧版本 / 查不到对象”理解成“可以直接覆盖”。

本文件包含：
  * Source           源端：版本对象、TTL 墓碑、可压缩的变更日志、条件写原语
  * LocalCache       本地缓存：离线暂存（写入合并）、快照、冲突隔离区
  * NaiveEngine      反例引擎：读不到就盲写（无条件 PUT），用于证明数据丢失
  * SafeEngine       安全引擎：只发条件写；按“有限窗口 / 全量保留”两种源端策略
                     分别表现为 共同版本对账 与 全血缘对账
  * FlakySource      网络故障包装：请求丢失 / 响应丢失，演示重试幂等
  * 两个演示场景 + 一个有界/无界成本对比仿真

只依赖标准库。运行：python3 -I cache_sync.py
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

# ----------------------------------------------------------------------
# 通用小工具
# ----------------------------------------------------------------------

ABSENT = object()                      # 源端“当前无活对象”的哨兵
CREATE = object()                      # 条件写的期望值：仅当 key 不存在时创建
TOMB_TTL = 10                         # 墓碑 / 变更日志保留窗口（tick 数）
ENTRY_COST = 120                       # 一条墓碑记录的示意存储成本（字节）
LOG_COST = 150                         # 一条变更日志的示意存储成本（字节）


def digest_of(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


class NetworkError(Exception):
    """模拟断连/超时：调用方不知道服务端到底有没有执行。"""


# ----------------------------------------------------------------------
# 数据结构
# ----------------------------------------------------------------------

@dataclass
class RemoteObj:
    vid: str
    value: str
    digest: str
    seq: int


@dataclass
class Event:
    """源端变更日志条目。"""
    seq: int
    tick: int
    key: str
    kind: str                 # "put" | "delete"
    vid: Optional[str]        # delete 事件为 None


@dataclass
class StagedOp:
    """离线暂存操作；对同一 key 的多次写入合并，base_vid 始终锚定最后同步点。"""
    key: str
    base_vid: Optional[str]   # 最后一次已知共同版本；None 表示已知“当时不存在”
    value: Optional[str]      # None 表示本地删除
    digest: Optional[str]
    updated_tick: int


@dataclass
class Decision:
    accepted: bool
    vid: Optional[str] = None       # 接受时新版本号
    actual_vid: Optional[str] = None  # 拒绝时远端当前版本号（None=当前无活对象）


@dataclass
class Conflict:
    key: str
    category: str                   # explained（历史可解释）/ uncertain（历史断档）
    reason: str
    local_value: Optional[str]
    remote_value: Optional[str]
    ancestry: list[str] = field(default_factory=list)


@dataclass
class SyncReport:
    pushed: list[str] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    network_failures: list[str] = field(default_factory=list)
    dedup_retries: list[str] = field(default_factory=list)
    blind_overwrites: list[str] = field(default_factory=list)
    rtt: int = 0


# ----------------------------------------------------------------------
# 源端
# ----------------------------------------------------------------------

class Source:
    """
    源端对象存储。

    不变量：
      * 每次成功写入分配全局单调递增、永不复用的 vid = v<seq>
      * 删除写入带 TTL 的墓碑；墓碑过期后 key 与普通“从未存在”不可区分
      * 变更日志：finite 策略按保留窗口压缩；retain 策略永久保留
    """

    def __init__(self, policy: str = "finite", tomb_ttl: int = TOMB_TTL):
        assert policy in ("finite", "retain")
        self.policy = policy
        self.tomb_ttl = tomb_ttl
        self.now = 0
        self.versions: dict[str, RemoteObj] = {}
        self.tombstones: dict[str, tuple[Optional[str], int]] = {}  # key -> (旧vid, 过期tick)
        self.log: list[Event] = []
        self.next_seq = 1
        self.compacted_seq = 0          # 已压缩到的最大 seq；base_seq<=它即历史断档
        self.rtt = 0

    # ---- 版本与时间 -------------------------------------------------

    def _alloc_vid(self) -> tuple[str, int]:
        seq = self.next_seq
        self.next_seq += 1
        return f"v{seq}", seq

    def tick(self, dt: int = 1) -> None:
        self.now += dt
        # 墓碑过期：删除历史消失，此后“查不到”不再携带任何解释
        for key in list(self.tombstones):
            _, expire = self.tombstones[key]
            if self.now >= expire:
                del self.tombstones[key]
        # finite 策略压缩变更日志；retain 策略什么都不做（代价在成本对比里体现）
        if self.policy == "finite":
            cutoff = self.now - self.tomb_ttl
            kept = []
            for e in self.log:
                if e.tick >= cutoff:
                    kept.append(e)
                else:
                    self.compacted_seq = max(self.compacted_seq, e.seq)
            self.log = kept

    # ---- 读 ---------------------------------------------------------

    def get(self, key: str):
        self.rtt += 1
        return self.versions.get(key, ABSENT)

    # ---- 无条件写（仅供“其他客户端”脚本和反例引擎使用） -------------

    def put(self, key: str, value: str) -> RemoteObj:
        self.rtt += 1
        vid, seq = self._alloc_vid()
        obj = RemoteObj(vid, value, digest_of(value), seq)
        self.versions[key] = obj
        self.tombstones.pop(key, None)
        self.log.append(Event(seq, self.now, key, "put", vid))
        return obj

    def delete(self, key: str) -> None:
        self.rtt += 1
        obj = self.versions.pop(key, None)
        old_vid = obj.vid if obj else None
        seq = self.next_seq
        self.next_seq += 1
        self.tombstones[key] = (old_vid, self.now + self.tomb_ttl)
        self.log.append(Event(seq, self.now, key, "delete", None))

    # ---- 条件写：整个安全模型的核心 ---------------------------------

    def put_iff(self, key: str, expected, value: str) -> Decision:
        """
        仅当远端当前版本 == expected（expected=CREATE 表示当前必须无活对象）时写入。
        这是比较并交换（CAS），一次 RTT 完成，读-判-写在源端原子发生。
        """
        self.rtt += 1
        cur = self.versions.get(key)
        cur_vid = cur.vid if cur else None
        if expected is CREATE:
            ok = cur is None
        else:
            ok = cur is not None and cur.vid == expected
        if not ok:
            return Decision(False, actual_vid=cur_vid)
        vid, seq = self._alloc_vid()
        obj = RemoteObj(vid, value, digest_of(value), seq)
        self.versions[key] = obj
        self.tombstones.pop(key, None)
        self.log.append(Event(seq, self.now, key, "put", vid))
        return Decision(True, vid=vid)

    def delete_iff(self, key: str, expected) -> Decision:
        self.rtt += 1
        cur = self.versions.get(key)
        cur_vid = cur.vid if cur else None
        if expected is CREATE:
            ok = cur is None
        else:
            ok = cur is not None and cur.vid == expected
        if not ok:
            return Decision(False, actual_vid=cur_vid)
        seq = self.next_seq
        self.next_seq += 1
        old = self.versions.pop(key)
        self.tombstones[key] = (old.vid, self.now + self.tomb_ttl)
        self.log.append(Event(seq, self.now, key, "delete", None))
        return Decision(True, vid=None)

    # ---- 血缘解释 ---------------------------------------------------

    def explain(self, key: str, base_vid: Optional[str]) -> tuple[list[str], bool]:
        """
        返回 key 在 base_vid 之后的变更链，以及是否发生历史断档。
        断档（gap）意味着：无法证明远端当前对象是从本地共同版本演化来的。
        """
        base_seq = int(base_vid[1:]) if base_vid else 0
        gap = base_seq > 0 and base_seq <= self.compacted_seq
        events = [
            f"{e.kind}({e.vid or '墓碑'})@t{e.tick}"
            for e in self.log
            if e.key == key and e.seq > base_seq
        ]
        return events, gap

    # ---- 成本计量 ---------------------------------------------------

    def storage(self) -> dict[str, int]:
        return {
            "live_bytes": sum(len(o.value.encode()) for o in self.versions.values()),
            "tomb_bytes": len(self.tombstones) * ENTRY_COST,
            "log_bytes": len(self.log) * LOG_COST,
            "tomb_count": len(self.tombstones),
            "log_count": len(self.log),
        }


class GuardedSource:
    """
    给安全引擎使用的源端视图：结构上禁止无条件写。
    安全引擎即使有 bug 也无法发出盲覆盖请求——拿不到那个 API。
    """

    def __init__(self, inner: Source):
        self.inner = inner

    def get(self, key):
        return self.inner.get(key)

    def put_iff(self, key, expected, value):
        return self.inner.put_iff(key, expected, value)

    def delete_iff(self, key, expected):
        return self.inner.delete_iff(key, expected)

    def explain(self, key, base_vid):
        return self.inner.explain(key, base_vid)

    @property
    def rtt(self):
        return self.inner.rtt


class FlakySource:
    """网络故障包装。fail_before：请求没到服务端；lose_response：服务端执行了但回包丢失。"""

    def __init__(self, inner, fail_before: set[str], lose_response: set[str]):
        self.inner = inner
        self.fail_before = set(fail_before)
        self.lose_response = set(lose_response)

    def _maybe_fail(self, key, will_execute):
        if key in self.fail_before:
            self.fail_before.discard(key)
            raise NetworkError(f"{key} 请求丢失（服务端未执行）")
        if key in self.lose_response:
            self.lose_response.discard(key)
            will_execute()
            raise NetworkError(f"{key} 响应丢失（服务端已执行，客户端不知情）")

    def get(self, key):
        return self.inner.get(key)

    def put_iff(self, key, expected, value):
        result = {}
        self._maybe_fail(key, lambda: result.update(r=self.inner.put_iff(key, expected, value)))
        return result.get("r") or self.inner.put_iff(key, expected, value)

    def delete_iff(self, key, expected):
        result = {}
        self._maybe_fail(key, lambda: result.update(r=self.inner.delete_iff(key, expected)))
        return result.get("r") or self.inner.delete_iff(key, expected)

    def explain(self, key, base_vid):
        return self.inner.explain(key, base_vid)

    @property
    def rtt(self):
        return self.inner.rtt


# ----------------------------------------------------------------------
# 本地缓存
# ----------------------------------------------------------------------

class LocalCache:
    def __init__(self, name: str):
        self.name = name
        self.snapshot: dict[str, RemoteObj] = {}     # 最后同步点的远端快照
        self.staged: dict[str, StagedOp] = {}        # 离线暂存（按 key 合并）
        self.conflicts: list[Conflict] = []

    def prime(self, key: str, obj: RemoteObj):
        self.snapshot[key] = obj

    def _base(self, key: str) -> Optional[str]:
        if key in self.staged:
            return self.staged[key].base_vid
        obj = self.snapshot.get(key)
        return obj.vid if obj else None

    def local_put(self, key: str, value: str, now: int):
        base = self._base(key)
        self.staged[key] = StagedOp(key, base, value, digest_of(value), now)

    def local_delete(self, key: str, now: int):
        base = self._base(key)
        self.staged[key] = StagedOp(key, base, None, None, now)

    def read(self, key: str):
        """离线读：暂存值优先，否则回落快照。"""
        if key in self.staged:
            op = self.staged[key]
            return f"<离线待同步 {'删除' if op.value is None else op.value!r}>"
        obj = self.snapshot.get(key)
        return ABSENT if obj is None else obj.value


# ----------------------------------------------------------------------
# 同步引擎
# ----------------------------------------------------------------------

class NaiveEngine:
    """
    反例：先 GET 再无条件 PUT/DELETE。
    墓碑过期后 GET 返回 ABSENT，它把这理解成“可以直接创建”——
    若源端其实已经删后重建，新对象会被静默覆盖（数据丢失）。
    """

    name = "朴素引擎（GET + 无条件PUT）"

    def sync(self, source: Source, cache: LocalCache) -> SyncReport:
        rtt_before = source.rtt
        report = SyncReport()
        for key, op in list(cache.staged.items()):
            cur = source.get(key)
            if op.value is None:                              # 本地删除
                if cur is not ABSENT:
                    if cur.vid != op.base_vid:
                        report.blind_overwrites.append(key)
                    source.delete(key)
                cache.snapshot.pop(key, None)
            else:                                             # 本地写入
                if cur is not ABSENT and cur.vid != op.base_vid:
                    report.blind_overwrites.append(key)       # 远端已偏离基线仍覆盖
                obj = source.put(key, op.value)
                cache.snapshot[key] = obj
            del cache.staged[key]
            report.pushed.append(key)
        report.rtt = source.rtt - rtt_before
        return report


class SafeEngine:
    """
    安全引擎：只发条件写，永不无条件覆盖。

    重连对账逻辑（每个暂存 key）：
      1. 以最后共同版本 base_vid 作期望值发 CAS；
      2. 被拒绝 => 远端在断连期间变了，拉当前对象 + 查变更日志做三方判断；
      3. 日志完整 => explained 冲突（可三方合并，平凡情况自动解决）；
         日志断档 => uncertain 冲突，隔离并交由人工/上层策略，绝不猜测覆盖。
    网络错误 => 操作留在暂存区，下次重试；重试靠内容摘要识别“其实已落盘”。
    """

    def __init__(self, mode: str):
        assert mode in ("version", "retain")
        self.mode = mode
        self.name = ("共同版本对账引擎（有限删除历史）" if mode == "version"
                     else "全血缘对账引擎（持续保留删除记录）")

    def sync(self, source, cache: LocalCache) -> SyncReport:
        rtt_before = source.rtt
        report = SyncReport()
        for key, op in list(cache.staged.items()):
            expected = op.base_vid if op.base_vid else CREATE
            try:
                if op.value is None:
                    decision = source.delete_iff(key, expected)
                else:
                    decision = source.put_iff(key, expected, op.value)
            except NetworkError as exc:
                report.network_failures.append(str(exc))
                continue  # 保留暂存，等待重试

            if decision.accepted:
                self._apply_success(cache, key, op, decision)
                report.pushed.append(key)
                continue

            # CAS 被拒绝：远端状态 != 共同版本，进入对账
            remote = source.get(key)
            # 幂等重试：上一次其实写成功了，只是回包丢了——内容相同即认领
            if remote is not ABSENT and op.value is not None and remote.digest == op.digest:
                cache.snapshot[key] = remote
                del cache.staged[key]
                report.dedup_retries.append(key)
                continue

            ancestry, gap = source.explain(key, op.base_vid)
            conflict = self._classify(key, op, remote, ancestry, gap)
            cache.conflicts.append(conflict)
            report.conflicts.append(conflict)
            if remote is not ABSENT:
                cache.snapshot[key] = remote
            else:
                cache.snapshot.pop(key, None)
            del cache.staged[key]

        report.rtt = source.rtt - rtt_before
        return report

    @staticmethod
    def _apply_success(cache, key, op: StagedOp, decision: Decision):
        if op.value is None:
            cache.snapshot.pop(key, None)
        else:
            cache.snapshot[key] = RemoteObj(
                decision.vid, op.value, op.digest, seq=-1
            )
        del cache.staged[key]

    def _classify(self, key, op: StagedOp, remote, ancestry, gap) -> Conflict:
        local = op.value
        if remote is ABSENT:
            remote_val = None
            if op.value is None:
                # 双方都删了：本可自动收敛，但 CAS 拒绝说明历史路径需要留痕
                reason = "远端与本地都删除了该对象（收敛删除，留痕）"
                category = "uncertain" if gap else "explained"
            else:
                reason = ("远端已删除而本地有离线写入：删除/编辑冲突；"
                          + ("删除记录已过期，无法确认是否曾同名重建，保守隔离"
                             if gap else "删除记录在窗口内，可三方合并"))
                category = "uncertain" if gap else "explained"
        else:
            remote_val = remote.value
            if remote.digest == op.digest:
                reason = "双方写入内容一致，可自动收敛（平凡合并）"
                category = "explained"
            else:
                reason = ("编辑/编辑分叉：本地基于共同版本 %s 修改，远端已演进到 %s"
                          % (op.base_vid or "空", remote.vid))
                if gap:
                    reason += "；共同版本早于日志窗口，血缘断裂，禁止猜测覆盖"
                    category = "uncertain"
                else:
                    reason += "；历史完整，具备 base/local/remote 三方合并条件"
                    category = "explained"
        return Conflict(key, category, reason, local, remote_val, ancestry)


# ----------------------------------------------------------------------
# 输出辅助
# ----------------------------------------------------------------------

def section(title: str):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def subsection(title: str):
    print("\n--- " + title + " ---")


def print_table(headers: list[str], rows: list[list[str]]):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows
              else len(h) for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)))


def bar(n: int, scale: int, width: int = 30) -> str:
    fill = max(1, int(round(n / scale * width))) if n else 0
    return "#" * min(fill, width) + ("+" if fill > width else "")


# ----------------------------------------------------------------------
# 世界构建：三个引擎跑同一份脚本
# ----------------------------------------------------------------------

def build_world(engine_kind: str):
    """返回 (source, cache, engine)。engine_kind: naive / version / retain。"""
    if engine_kind == "naive":
        source = Source(policy="finite")
        engine = NaiveEngine()
        engine_source = source
    elif engine_kind == "version":
        source = Source(policy="finite")
        engine = SafeEngine("version")
        engine_source = GuardedSource(source)
    else:
        source = Source(policy="retain")
        engine = SafeEngine("retain")
        engine_source = GuardedSource(source)
    cache = LocalCache(engine.name)
    return source, cache, engine, engine_source


def seed_common(source: Source, cache: LocalCache, keys: dict[str, str]):
    for k, v in keys.items():
        cache.prime(k, source.put(k, v))


# ----------------------------------------------------------------------
# 场景 1：同名重建（删除记录仍在窗口内）
# ----------------------------------------------------------------------

def scenario_one():
    section("场景 1：断连期间 源端删除 -> 同名重建 -> 再次更新（删除记录未过期）")
    initial = {"doc.txt": "v1原始内容"}
    worlds = {kind: build_world(kind) for kind in ("naive", "version", "retain")}

    for source, cache, _, _ in worlds.values():
        seed_common(source, cache, initial)
        source.tick(1)
        # —— 缓存断连 ——
        cache.local_put("doc.txt", "离线编辑内容", source.now)
        # 源端被其他客户端改动
        source.delete("doc.txt")                 # t2 墓碑
        source.tick(1)
        source.put("doc.txt", "重建内容A")        # t3 同名重建，新 vid
        source.tick(1)
        source.put("doc.txt", "重建内容B")        # t4 再次更新

    subsection("时间线（TTL=%d tick，重连发生在 t4，全部记录仍在窗口内）" % TOMB_TTL)
    print("  t1  缓存本地写入 doc.txt（基线 v1，离线暂存）")
    print("  t2  源端删除 doc.txt（墓碑，%d tick 后过期）" % TOMB_TTL)
    print("  t3  源端同名重建 doc.txt = '重建内容A'（分配全新 vid，旧 vid 不复用）")
    print("  t4  源端更新 doc.txt = '重建内容B'；缓存重连对账")

    results = {}
    for kind, (source, cache, engine, engine_source) in worlds.items():
        report = engine.sync(engine_source, cache)
        results[kind] = (source, cache, report)

    rows = []
    for kind, (source, cache, report) in results.items():
        final = source.get("doc.txt")
        rows.append([
            engine_label(kind),
            "丢失!" if report.blind_overwrites else "保留",
            final.value if final is not ABSENT else "<不存在>",
            str(len(report.conflicts)),
            report.conflicts[0].category if report.conflicts else "-",
            str(report.rtt),
        ])
    subsection("重连同步结果")
    print_table(["引擎", "源端重建数据", "同步后源端值", "冲突数", "冲突性质", "RTT"], rows)

    src_n, _, rep_n = results["naive"]
    assert rep_n.blind_overwrites == ["doc.txt"], "朴素引擎必须发生盲覆盖"
    assert src_n.get("doc.txt").value == "离线编辑内容", "朴素引擎应已覆盖重建对象"
    for kind in ("version", "retain"):
        src, cache, rep = results[kind]
        assert src.get("doc.txt").value == "重建内容B", f"{kind} 不得破坏源端对象"
        assert len(rep.conflicts) == 1 and rep.conflicts[0].category == "explained"
    subsection("安全引擎记录的冲突血缘（窗口内，可三方合并）")
    c = results["version"][1].conflicts[0]
    print("  key        :", c.key)
    print("  本地值     :", repr(c.local_value), " 远端值:", repr(c.remote_value))
    print("  远端变更链 :", " -> ".join(c.ancestry))
    print("  判定       :", c.reason)
    print("\n  结论：朴素引擎把源端的重建对象静默覆盖（数据丢失）；")
    print("  两个安全引擎的 CAS 均被拒绝，源端对象原样保留，冲突带着完整血缘进隔离区。")


def engine_label(kind: str) -> str:
    return {"naive": "朴素引擎", "version": "共同版本对账",
            "retain": "全血缘对账"}[kind]


# ----------------------------------------------------------------------
# 场景 2：删除记录过期 + 同名重建 + 本地写入重试
# ----------------------------------------------------------------------

def scenario_two():
    section("场景 2：墓碑过期 / 日志压缩 后的同名重建，叠加断网写入重试")
    initial = {"doc.txt": "v1原始内容",
               "a.json": "{\"k\":1}",
               "b.json": "{\"k\":2}"}
    worlds = {kind: build_world(kind) for kind in ("naive", "version", "retain")}
    for source, cache, _, _ in worlds.values():
        seed_common(source, cache, initial)
        # —— 断连 ——
        cache.local_put("doc.txt", "离线编辑内容", source.now)
        cache.local_put("a.json", "{\"k\":1,\"offline\":true}", source.now)
        cache.local_put("b.json", "{\"k\":2,\"offline\":true}", source.now)

        # 源端：删除 doc.txt，等待墓碑过期，再同名重建并更新
        source.delete("doc.txt")
        source.tick(TOMB_TTL + 2)          # 墓碑已过期；finite 日志同步压缩
        source.put("doc.txt", "墓碑过期后的重建对象")
        source.tick(1)
        source.put("doc.txt", "重建对象的二次更新")

    subsection("时间线")
    print("  t1     三个 key 各产生离线写入（doc.txt 基线 v1）")
    print("  t1     源端删除 doc.txt")
    print("  t%d    墓碑过期、finite 策略压缩变更日志（删除历史彻底消失）" % (TOMB_TTL + 2))
    print("  t%d    源端同名重建 doc.txt 并再次更新——GET 已无法看出它曾经被删过"
          % (TOMB_TTL + 4))
    print("  重连   a.json 请求丢失；b.json 响应丢失（服务端已执行），触发重试")

    outcomes = {}
    for kind, (source, cache, engine, engine_source) in worlds.items():
        if kind == "naive":
            # 朴素引擎直接用裸 source；故障只包装条件写接口，故重试演示针对安全引擎
            wrapped = source
        else:
            wrapped = FlakySource(
                GuardedSource(source),
                fail_before={"a.json"},
                lose_response={"b.json"},
            )
        first = engine.sync(wrapped, cache)
        # 第二次同步：重试暂存区里因网络错误留下的操作
        second = engine.sync(wrapped, cache)
        outcomes[kind] = (source, cache, first, second)

    rows = []
    for kind, (source, cache, r1, r2) in outcomes.items():
        final = source.get("doc.txt")
        rows.append([
            engine_label(kind),
            "丢失!" if (r1.blind_overwrites or r2.blind_overwrites) else "保留",
            final.value if final is not ABSENT else "<不存在>",
            f"{len(r1.conflicts) + len(r2.conflicts)}",
            (r1.conflicts + r2.conflicts)[0].category
            if (r1.conflicts + r2.conflicts) else "-",
            str(r1.rtt + r2.rtt),
        ])
    subsection("对账结果")
    print_table(["引擎", "重建数据", "同步后源端值", "冲突", "冲突性质", "总RTT"], rows)

    subsection("重试幂等过程（安全引擎，以共同版本对账为例）")
    _, cache_v, r1, r2 = outcomes["version"]
    print("  第一次同步网络事件 :", "; ".join(r1.network_failures))
    print("  第二次同步         : a.json 请求重发后被接受；")
    print("                       b.json 重发收到 CAS 拒绝，但内容摘要一致 => 认领地写入成功")
    print("  摘要去重认领的 key :", r2.dedup_retries or r1.dedup_retries)
    assert (r1.dedup_retries + r2.dedup_retries) == ["b.json"]
    assert "a.json" in r1.pushed + r2.pushed
    assert "b.json" not in r1.pushed + r2.pushed  # b 走摘要认领，未二次落盘

    subsection("doc.txt：查不到旧版本时两种策略的不同反应")
    for kind in ("naive", "version", "retain"):
        src, cache, r1, r2 = outcomes[kind]
        conf = r1.conflicts + r2.conflicts
        print(f"\n  [{engine_label(kind)}]")
        if conf:
            c = conf[0]
            print("  分类:", c.category, "| 血缘:", " -> ".join(c.ancestry) or "<无残留日志>")
            print("  判定:", c.reason)
        else:
            print("  无冲突记录（盲写已发生，源端值被替换）")

    # 断言安全性质
    src_n = outcomes["naive"][0]
    assert src_n.get("doc.txt").value == "离线编辑内容"  # 重建对象被覆盖
    src_v, cache_v2, _, _ = outcomes["version"]
    assert src_v.get("doc.txt").value == "重建对象的二次更新"
    vc = cache_v2.conflicts[0]
    assert vc.category == "uncertain"                     # 历史断档 => 保守隔离，不猜
    src_r, cache_r, _, _ = outcomes["retain"]
    assert src_r.get("doc.txt").value == "重建对象的二次更新"
    assert cache_r.conflicts[0].category == "explained"   # 全量历史 => 仍然可解释
    print("\n  关键结论：")
    print("  * 朴素引擎 GET 得到 ABSENT 就直接创建，覆盖了源端的重建对象（真实数据丢失）；")
    print("  * 共同版本对账：CAS 失败 + 日志断档 => 标记 uncertain 隔离，有界存储下依然安全；")
    print("  * 全血缘对账：墓碑/日志从未删除，冲突始终可解释、可三方合并，代价是存储无界。")


# ----------------------------------------------------------------------
# 成本对比仿真：持续保留 vs 有限窗口
# ----------------------------------------------------------------------

def cost_simulation():
    section("成本仿真：持续保留删除记录  vs  按共同版本重新对账（有界窗口）")
    import random
    rng = random.Random(42)

    N_KEYS = 200
    TICKS = 40
    WINDOW = TOMB_TTL
    CHURN = 0.05           # 每 tick 删后重建的 key 比例
    UPDATES = 0.05         # 每 tick 普通更新比例
    OFFLINE_START, RECONNECT = 5, 30
    KEYS = [f"obj/{i:03d}" for i in range(N_KEYS)]

    # 预生成同一份“世界脚本”，三种策略逐 tick 重放完全相同的事件，
    # 保证差异只来自引擎与历史保留策略，而不是随机序列。
    script = []
    used_for_offline: set[str] = set()
    offline_plan: list[tuple[str, int]] = []
    for t in range(1, TICKS + 1):
        deletes = rng.sample(KEYS, int(N_KEYS * CHURN))
        rebuilds = rng.sample(KEYS, int(N_KEYS * CHURN))
        updates = rng.sample(KEYS, int(N_KEYS * UPDATES))
        offline = []
        if OFFLINE_START <= t < RECONNECT and t % 5 == 0:
            pool = [k for k in KEYS if k not in used_for_offline]
            offline = rng.sample(pool, 20)
            used_for_offline.update(offline)
            offline_plan.extend((k, t) for k in offline)
        script.append((t, deletes, rebuilds, updates, offline))

    def run(policy: str):
        source = Source(
            policy="retain" if policy == "retain" else "finite",
            tomb_ttl=WINDOW,
        )
        cache = LocalCache(policy)
        if policy == "naive":
            engine: object = NaiveEngine()
            esrc = source
        else:
            engine = SafeEngine("version" if policy == "finite" else "retain")
            esrc = GuardedSource(source)
        for k in KEYS:
            cache.prime(k, source.put(k, f"init-{k}"))

        checkpoints = []
        for t, deletes, rebuilds, updates, offline in script:
            for k in deletes:
                source.delete(k)
            source.tick(1)
            for k in rebuilds:                       # 隔 1 tick 的同名重建
                if k not in source.versions:
                    source.put(k, f"rebuilt-{t}")
            for k in updates:
                source.put(k, f"upd-{t}")
            for k in offline:
                cache.local_put(k, f"offline-{t}", t)
            if t in (10, 20, 30, 40):
                s = source.storage()
                checkpoints.append((t, s["tomb_count"], s["log_count"],
                                    s["tomb_bytes"] + s["log_bytes"]))

        report = engine.sync(esrc, cache)
        return checkpoints, report, source

    finite_cp, finite_rep, finite_src = run("finite")
    retain_cp, retain_rep, retain_src = run("retain")
    naive_cp, naive_rep, naive_src = run("naive")
    writes = len(offline_plan)

    subsection("源端删除历史存储增长（墓碑数 / 日志条数 / 合计字节）")
    rows = []
    for (tf, tm, lg, by), (tr, tm2, lg2, by2), (tn, tm3, lg3, by3) in zip(
            finite_cp, retain_cp, naive_cp):
        rows.append([f"t{tf}", f"{tm} / {lg} / {by}",
                     f"{tm2} / {lg2} / {by2}", f"{tm3} / {lg3} / {by3}"])
    print_table(["时刻", "有限窗口(墓碑/日志/字节)", "持续保留", "朴素引擎同finite源端"], rows)

    subsection("增长示意（日志条数，刻度按 t40 最大值归一）")
    max_log = max(c[2] for c in retain_cp)
    for label, cps in (("有限窗口", finite_cp), ("持续保留", retain_cp)):
        print(f"  {label}:")
        for t, _, logs, _ in cps:
            print(f"    t{t:<3} {bar(logs, max(1, max_log))} {logs}")

    subsection("重连同步代价（%d 个离线写入，断连 %d tick ≫ 窗口 %d tick，同一事件脚本）"
               % (writes, RECONNECT - OFFLINE_START, WINDOW))
    def rep_row(label, rep, src):
        s = src.storage()
        return [label, str(rep.rtt),
                str(len(rep.pushed)),
                str(sum(1 for c in rep.conflicts if c.category == "explained")),
                str(sum(1 for c in rep.conflicts if c.category == "uncertain")),
                str(len(rep.blind_overwrites)),
                str(s["tomb_bytes"] + s["log_bytes"])]
    print_table(["策略", "RTT", "成功推送", "可解释冲突", "不确定冲突",
                 "盲覆盖(丢数据)", "删除历史字节"],
                [rep_row("朴素/finite", naive_rep, naive_src),
                 rep_row("共同版本/finite", finite_rep, finite_src),
                 rep_row("全血缘/retain", retain_rep, retain_src)])

    subsection("代价对比结论")
    print("  1. 存储：有限窗口的墓碑+日志保持 O(churn×窗口) 的有界常数（仿真中稳定在")
    print("     300 条上下）；持续保留随时间线性无界增长（t40 已达 %d 条，差 %d 倍且差距"
          % (retain_cp[-1][2],
             retain_cp[-1][2] // max(1, finite_cp[-1][2])))
    print("     随运行时间持续扩大，长生命周期桶还需要额外的 GC/分层存储来兜底。")
    print("  2. RTT：无竞争 key 安全引擎只需 1 次条件写，朴素引擎固定 GET+PUT=2 次；")
    print("     冲突 key 安全引擎多 1 次 GET 取证，与朴素持平，正确性却完全不同。")
    print("  3. 冲突：同一脚本下两个安全引擎的 CAS 拒绝集合完全相同（共 %d 个分叉），"
          % len(finite_rep.conflicts))
    print("     区别只在解释力——窗口内的为 explained 可三方合并；超过窗口的共同版本对账")
    print("     判为 uncertain 保守隔离；全血缘对账全部 explained。两者盲覆盖均为零。")
    print("  4. 工程取舍：窗口取 > 典型离线时长可让绝大多数冲突保持 explained；超长离线")
    print("     退化为人工/上层合并，正确性不依赖源端无限记忆；持续保留则用无界存储")
    print("     换自动合并率，适合删除量小、合规要求全量审计的桶。")

    # 安全断言
    assert not finite_rep.blind_overwrites and not retain_rep.blind_overwrites
    assert naive_rep.blind_overwrites
    # 同脚本下两个安全引擎看到的分叉集合一致，只是分类不同
    assert len(finite_rep.conflicts) == len(retain_rep.conflicts)
    assert {c.key for c in finite_rep.conflicts} == {c.key for c in retain_rep.conflicts}
    assert all(c.category == "uncertain" for c in finite_rep.conflicts)
    assert all(c.category == "explained" for c in retain_rep.conflicts)
    finite_stored = finite_src.storage()["tomb_bytes"] + finite_src.storage()["log_bytes"]
    retain_stored = retain_src.storage()["tomb_bytes"] + retain_src.storage()["log_bytes"]
    assert retain_stored > finite_stored * 3


def main():
    print("#" * 78)
    print("# 离线对象缓存原型：同名重建 / 删除记录过期 / 写入重试 的冲突处理与成本对比")
    print("#" * 78)
    scenario_one()
    scenario_two()
    cost_simulation()
    section("全部断言通过：安全引擎在任何历史保留策略下都没有发生盲覆盖")


if __name__ == "__main__":
    main()
