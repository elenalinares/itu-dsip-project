// Package pipeline describes the steps of the ML pipeline as plain data.
//
// main.go runs these steps inside a Dagger container. Keeping them here,
// without any Dagger types, means they can be unit tested with `go test`
// without a Dagger engine.
package pipeline

import (
	"fmt"
	"strings"
)

// Step is one command of the training pipeline.
type Step struct {
	Name string
	Args []string
}

// PythonModule is the command that runs a module of our package,
// for example PythonModule("src.dataset") -> python -m src.dataset.
func PythonModule(module string, args ...string) []string {
	return append([]string{"python", "-m", module}, args...)
}

// TrainSteps are the decomposed training notebook, in the order they run.
func TrainSteps() []Step {
	return []Step{
		// .git is not copied into the container, and without it `dvc pull`
		// refuses to run, so the metadata CSVs would be missing.
		{Name: "dvc without git", Args: []string{"dvc", "config", "--local", "core.no_scm", "true"}},
		{Name: "pull metadata", Args: []string{"dvc", "pull"}},
		{Name: "download images", Args: PythonModule("src.dataset")},
		{Name: "validate and split", Args: PythonModule("src.features")},
		{Name: "train", Args: PythonModule("src.modeling.train")},
		{Name: "export model", Args: PythonModule("src.modeling.predict", "export-pickle")},
	}
}

// ImageAddress is where the serving image is pushed: ghcr.io/<owner>/model-serve:<tag>.
// GitHub Container Registry only accepts lowercase owners, and a tag
// cannot be empty or contain spaces, colons or slashes.
func ImageAddress(owner, tag string) (string, error) {
	switch {
	case owner == "":
		return "", fmt.Errorf("owner is empty")
	case owner != strings.ToLower(owner):
		return "", fmt.Errorf("owner %q must be lowercase", owner)
	case tag == "":
		return "", fmt.Errorf("tag is empty")
	case strings.ContainsAny(tag, " :/"):
		return "", fmt.Errorf("tag %q contains a space, colon or slash", tag)
	}
	return "ghcr.io/" + owner + "/model-serve:" + tag, nil
}
