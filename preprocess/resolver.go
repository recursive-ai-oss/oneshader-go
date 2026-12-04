package preprocess

import (
	"errors"
	"io/fs"
	"strings"
)

// IncludeRequest asks a resolver for the file an #include names.
type IncludeRequest struct {
	// Name is the file name as written between the quotes or angle brackets (after macro expansion).
	Name string
	// Angled is true for <name>, false for "name".
	Angled bool
	// From is the path of the file containing the #include, as an earlier Resolve returned it (or the
	// main file's name).
	From string
}

// IncludeFile is a file a resolver found. Path is the name the compiler uses for it from then on: in
// diagnostics, in __FILE__, in Result.Files, and as From for includes inside it. Resolving the same file
// twice must give the same Path; #pragma once relies on it.
type IncludeFile struct {
	// Path is the resolved path, which relative includes inside the file start from.
	Path string
	// Data is the file contents.
	Data []byte
}

// IncludeResolver finds the files that #include names. A resolver reports a missing file by returning an
// error that satisfies errors.Is(err, ErrNotFound), ideally a *NotFoundError that lists the places it
// searched; any other error is reported as an unreadable file.
type IncludeResolver interface {
	Resolve(req IncludeRequest) (IncludeFile, error)
}

// ErrNotFound is the sentinel for a missing include file.
var ErrNotFound = errors.New("include file not found")

// NotFoundError is a missing include file together with the paths that were tried, for the diagnostic.
type NotFoundError struct {
	// Name is the name the include asked for.
	Name string
	// Searched is the places that were tried, in order.
	Searched []string
}

// Error implements error: it describes what went wrong.
func (e *NotFoundError) Error() string {
	return "include file " + e.Name + " not found (searched: " + strings.Join(e.Searched, ", ") + ")"
}

// Is makes errors.Is(err, ErrNotFound) and errors.Is(err, fs.ErrNotExist) true.
func (e *NotFoundError) Is(target error) bool {
	return target == ErrNotFound || target == fs.ErrNotExist
}

// ResolverFunc adapts a function to IncludeResolver.
type ResolverFunc func(req IncludeRequest) (IncludeFile, error)

// Resolve calls f.
func (f ResolverFunc) Resolve(req IncludeRequest) (IncludeFile, error) { return f(req) }

// SearchPath is the standard include lookup over any store of files that Read can open. A quoted include
// looks in the including file's folder first, then in Dirs in order; an angled include tries Dirs first
// and the including file's folder last. Names use '/' (a backslash is read as one), "." and ".." segments
// are folded away, and the first candidate that Read returns wins.
type SearchPath struct {
	// Dirs are the include directories, searched in order.
	Dirs []string
	// Read returns the contents of the file at the slash-separated path, or an error satisfying
	// errors.Is(err, ErrNotFound) (fs.ErrNotExist is accepted too) when there is none.
	Read func(path string) ([]byte, error)
}

// Resolve implements IncludeResolver.
func (s *SearchPath) Resolve(req IncludeRequest) (IncludeFile, error) {
	name := strings.ReplaceAll(req.Name, "\\", "/")
	var cands []string
	base := dirOf(req.From)
	if !req.Angled {
		cands = append(cands, JoinPath(base, name))
	}
	for _, d := range s.Dirs {
		cands = append(cands, JoinPath(d, name))
	}
	if req.Angled {
		cands = append(cands, JoinPath(base, name))
	}
	for _, c := range cands {
		data, err := s.Read(c)
		if err == nil {
			return IncludeFile{Path: c, Data: data}, nil
		}
		if !errors.Is(err, ErrNotFound) && !errors.Is(err, fs.ErrNotExist) {
			return IncludeFile{}, err
		}
	}
	return IncludeFile{}, &NotFoundError{Name: req.Name, Searched: cands}
}

// FSResolver returns the standard lookup over an fs.FS, with include directories dirs (paths inside
// fsys). Files found there are named by their path in fsys.
func FSResolver(fsys fs.FS, dirs ...string) IncludeResolver {
	return &SearchPath{Dirs: dirs, Read: func(path string) ([]byte, error) {
		if !fs.ValidPath(path) {
			return nil, ErrNotFound
		}
		return fs.ReadFile(fsys, path)
	}}
}

func dirOf(path string) string {
	if i := strings.LastIndexByte(path, '/'); i >= 0 {
		return path[:i]
	}
	return ""
}

// JoinPath joins dir and name with '/', folds "." and ".." segments and drops empty ones. A ".." with
// nothing to remove is dropped, so the result never leaves the root. A leading '/' in dir is kept.
func JoinPath(dir, name string) string {
	full := name
	if dir != "" {
		full = dir + "/" + name
	}
	var parts []string
	for _, seg := range strings.Split(full, "/") {
		switch seg {
		case "", ".":
		case "..":
			if len(parts) > 0 {
				parts = parts[:len(parts)-1]
			}
		default:
			parts = append(parts, seg)
		}
	}
	out := strings.Join(parts, "/")
	if strings.HasPrefix(dir, "/") {
		out = "/" + out
	}
	return out
}
