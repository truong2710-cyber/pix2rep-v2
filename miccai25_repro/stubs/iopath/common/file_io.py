class _P:
    def open(self, path, mode="rb"):
        return open(path, mode)
g_pathmgr = _P()
