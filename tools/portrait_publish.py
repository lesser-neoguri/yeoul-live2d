"""Install checked local outputs together, retaining a recoverable first pass."""
import filecmp
import time


def _move(src,dest):
    # On Windows a finished renderer or indexer can still be releasing a
    # handle. Retry the exact operation, never overwrite another staging tree.
    for seconds in (0.,.04,.12,.3,.7,1.6):
        if seconds:
            time.sleep(seconds)
        if dest.exists():
            raise FileExistsError(str(dest))
        try:
            src.rename(dest)
        except PermissionError:
            if seconds==1.6:
                raise
        else:
            return


def install(run,stage,previous,names):
    """Both directories are owned by this job. Never move a user's input."""
    root=run.resolve(strict=True)
    for directory in (stage,previous):
        if root not in directory.resolve().parents:
            raise ValueError("Candidate and backup must be inside this job")
    items=[]
    for name in names:
        if not name or name in (".","..") or "/" in name or "\\" in name or ":" in name:
            raise ValueError("Expected top level job output")
        old=run/name
        new=stage/name
        if old.resolve().parent!=root or new.resolve().parent!=stage.resolve():
            raise ValueError("A job output points outside its staging directory")
        if old.is_file() and new.is_file() and filecmp.cmp(old,new,shallow=False):
            continue
        items.append((old,new,previous/name))
    previous.mkdir()
    undo=[]
    try:
        for old,new,backup in items:
            if old.exists():
                _move(old,backup)
                undo.append((backup,old))
            if new.exists():
                _move(new,old)
                undo.append((old,new))
    except OSError as exc:
        print("Cannot install checked layers:",str(exc),flush=True)
        for src,dest in reversed(undo):
            _move(src,dest)
        # This job created this directory. rmdir only accepts an empty backup.
        previous.rmdir()
        raise
