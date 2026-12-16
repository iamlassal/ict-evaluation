package main

import (
	"embed"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

//go:embed web/*
var assets embed.FS

type Trial struct {
	ID     string   `json:"id"`
	Task   string   `json:"task"`
	Robot  string   `json:"robot"`
	FPS    float64  `json:"fps"`
	Frames []string `json:"frames"` // filenames in original frame order
	State  string   `json:"state"`
}

type Event struct {
	Status string `json:"status"`
	Frame  *int   `json:"frame"`
}

type Annotation struct {
	SchemaVersion int              `json:"schema_version"`
	TrialID       string           `json:"trial_id"`
	State         string           `json:"state"`
	Events        map[string]Event `json:"events"`
	Notes         string           `json:"notes"`
}

func readJSON(path string, value any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, value)
}

func loadTrial(root, id string) (Trial, error) {
	t := Trial{ID: id, State: "unannotated"}
	dir := filepath.Join(root, "trials", id)
	// Only task and robot are read into the public metadata; outcome is never sent.
	var label struct {
		Task  string `json:"task"`
		Robot string `json:"robot"`
	}
	if err := readJSON(filepath.Join(dir, "label.json"), &label); err != nil {
		return t, err
	}
	t.Task, t.Robot = label.Task, label.Robot
	metadata, err := os.ReadFile(filepath.Join(dir, "video_info.txt"))
	if err != nil {
		return t, err
	}
	for _, line := range strings.Split(string(metadata), "\n") {
		key, value, ok := strings.Cut(line, ":")
		if ok && strings.TrimSpace(key) == "fps_used" {
			t.FPS, err = strconv.ParseFloat(strings.TrimSpace(value), 64)
			if err != nil {
				return t, err
			}
		}
	}
	if t.FPS <= 0 {
		return t, fmt.Errorf("missing or invalid fps_used")
	}
	files, err := filepath.Glob(filepath.Join(dir, "events_visualization", "frame_*.jpg"))
	if err != nil {
		return t, err
	}
	for _, f := range files {
		t.Frames = append(t.Frames, filepath.Base(f))
	}
	sort.Strings(t.Frames)
	if len(t.Frames) == 0 {
		return t, fmt.Errorf("no frames")
	}
	return t, nil
}

func writeJSON(w http.ResponseWriter, value any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(value)
}

func annotationPath(root, id string) string {
	return filepath.Join(root, "annotations", id+".json")
}

func saveAnnotation(path string, a Annotation) error {
	data, err := json.MarshalIndent(a, "", "  ")
	if err != nil {
		return err
	}
	// Rename within the same directory so a failed write does not truncate the old file.
	f, err := os.CreateTemp(filepath.Dir(path), ".annotation-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.Write(append(data, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), path)
}

func newServer(root string) (http.Handler, error) {
	entries, err := os.ReadDir(filepath.Join(root, "trials"))
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Join(root, "annotations"), 0755); err != nil {
		return nil, err
	}
	trials := map[string]Trial{}
	ids := []string{}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		t, err := loadTrial(root, entry.Name())
		if err != nil {
			return nil, fmt.Errorf("trial %s: %w", entry.Name(), err)
		}
		trials[t.ID] = t
		ids = append(ids, t.ID)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/trials", func(w http.ResponseWriter, r *http.Request) {
		list := []Trial{}
		for _, id := range ids {
			t := trials[id]
			t.Frames = nil
			var a Annotation
			err := readJSON(annotationPath(root, id), &a)
			if err == nil {
				t.State = a.State
			} else if !os.IsNotExist(err) {
				http.Error(w, err.Error(), 500)
				return
			}
			list = append(list, t)
		}
		writeJSON(w, list)
	})
	mux.HandleFunc("GET /api/trials/{id}", func(w http.ResponseWriter, r *http.Request) {
		t, ok := trials[r.PathValue("id")]
		if !ok {
			http.NotFound(w, r)
			return
		}
		var a Annotation
		err := readJSON(annotationPath(root, t.ID), &a)
		if os.IsNotExist(err) {
			a = Annotation{SchemaVersion: 1, TrialID: t.ID, State: "unannotated", Events: map[string]Event{}}
		} else if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		writeJSON(w, struct {
			Trial
			Annotation Annotation `json:"annotation"`
		}{t, a})
	})
	mux.HandleFunc("GET /api/trials/{id}/frames/{index}", func(w http.ResponseWriter, r *http.Request) {
		t, ok := trials[r.PathValue("id")]
		i, err := strconv.Atoi(r.PathValue("index"))
		if !ok || err != nil || i < 0 || i >= len(t.Frames) {
			http.NotFound(w, r)
			return
		}
		http.ServeFile(w, r, filepath.Join(root, "trials", t.ID, "events_visualization", t.Frames[i]))
	})
	mux.HandleFunc("PUT /api/trials/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		if _, ok := trials[id]; !ok {
			http.NotFound(w, r)
			return
		}
		var a Annotation
		if err := json.NewDecoder(r.Body).Decode(&a); err != nil {
			http.Error(w, err.Error(), 400)
			return
		}
		a.TrialID = id
		a.SchemaVersion = 1
		if err := saveAnnotation(annotationPath(root, id), a); err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	web, _ := fs.Sub(assets, "web")
	mux.Handle("GET /", http.FileServer(http.FS(web)))
	return mux, nil
}

func main() {
	root := flag.String("dataset", "dataset", "dataset directory")
	addr := flag.String("addr", "127.0.0.1:8765", "HTTP listen address")
	flag.Parse()
	handler, err := newServer(*root)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("Open http://%s", *addr)
	log.Fatal(http.ListenAndServe(*addr, handler))
}
