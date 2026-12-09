package pipeline

import (
	"slices"
	"testing"
)

func TestPythonModule(t *testing.T) {
	tests := []struct {
		name   string
		module string
		args   []string
		want   []string
	}{
		{"module only", "src.dataset", nil, []string{"python", "-m", "src.dataset"}},
		{"module with one argument", "src.modeling.predict", []string{"export-pickle"},
			[]string{"python", "-m", "src.modeling.predict", "export-pickle"}},
		{"module with two arguments", "src.modeling.train", []string{"--num-epochs", "1"},
			[]string{"python", "-m", "src.modeling.train", "--num-epochs", "1"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := PythonModule(tt.module, tt.args...); !slices.Equal(got, tt.want) {
				t.Errorf("PythonModule(%q, %q) = %q, want %q", tt.module, tt.args, got, tt.want)
			}
		})
	}
}

func TestTrainStepsOrder(t *testing.T) {
	position := map[string]int{}
	for i, step := range TrainSteps() {
		position[step.Name] = i
	}

	// Each step needs the output of the one before it.
	tests := []struct {
		before, after string
	}{
		{"dvc without git", "pull metadata"},
		{"pull metadata", "download images"}, // images are listed in the metadata
		{"download images", "validate and split"},
		{"validate and split", "train"}, // training reads the split csv files
		{"train", "export model"},       // the export needs the checkpoint
	}
	for _, tt := range tests {
		t.Run(tt.before+" before "+tt.after, func(t *testing.T) {
			b, okB := position[tt.before]
			a, okA := position[tt.after]
			if !okB || !okA {
				t.Fatalf("missing step: %q found %v, %q found %v", tt.before, okB, tt.after, okA)
			}
			if b >= a {
				t.Errorf("%q runs at %d, but must run before %q at %d", tt.before, b, tt.after, a)
			}
		})
	}
}

func TestTrainStepsAreComplete(t *testing.T) {
	steps := TrainSteps()
	if len(steps) != 6 {
		t.Fatalf("got %d steps, want 6", len(steps))
	}
	seen := map[string]bool{}
	for _, step := range steps {
		if step.Name == "" || len(step.Args) == 0 {
			t.Errorf("step %+v has no name or no command", step)
		}
		if seen[step.Name] {
			t.Errorf("step name %q is used twice", step.Name)
		}
		seen[step.Name] = true
	}
	// The last step must produce artifacts/model.pkl, the file the API serves
	last := steps[len(steps)-1].Args
	if !slices.Equal(last, PythonModule("src.modeling.predict", "export-pickle")) {
		t.Errorf("last step is %q, want the model export", last)
	}
}

func TestImageAddress(t *testing.T) {
	tests := []struct {
		name    string
		owner   string
		tag     string
		want    string
		wantErr bool
	}{
		{"commit sha", "elenalinares", "0e2ca1c", "ghcr.io/elenalinares/model-serve:0e2ca1c", false},
		{"dev tag", "elenalinares", "dev", "ghcr.io/elenalinares/model-serve:dev", false},
		{"uppercase owner", "ElenaLinares", "dev", "", true},
		{"empty owner", "", "dev", "", true},
		{"empty tag", "elenalinares", "", "", true},
		{"tag with colon", "elenalinares", "v1:2", "", true},
		{"tag with space", "elenalinares", "my tag", "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ImageAddress(tt.owner, tt.tag)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ImageAddress(%q, %q) error = %v, wantErr %v", tt.owner, tt.tag, err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("ImageAddress(%q, %q) = %q, want %q", tt.owner, tt.tag, got, tt.want)
			}
		})
	}
}
