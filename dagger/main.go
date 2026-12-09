// Pipeline for the vial classifier: runs the project's steps in containers.
//
// Each step is a Dagger function, so it runs the same way on a laptop
// (`dagger call <function>`) and in GitHub Actions.

package main

import (
	"context"

	"dagger/vial-pipeline/internal/dagger"
)

const (
	pythonImage = "python:3.13-slim"
	// Same versions as the reference run in docs/baseline.md. CPU wheels keep
	// the image small; training does not use a GPU.
	torchVersion       = "2.14.1"
	torchvisionVersion = "0.29.1"
	torchIndexURL      = "https://download.pytorch.org/whl/cpu"
)

type VialPipeline struct{}

// Run the pytest suite inside a Python container
func (m *VialPipeline) Test(
	ctx context.Context,
	// Project root. Defaults to the repository this module lives in.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) (string, error) {
	return m.PythonEnv(source).
		WithExec([]string{"python", "-m", "pytest", "-v"}).
		Stdout(ctx)
}

// Train the model and return the artifacts directory (checkpoint, model.pkl, metrics, drift baseline)
//
// Runs the decomposed notebook, one step per module:
// data (src.dataset) -> validation + split (src.features) -> training (src.modeling.train)
// -> packaging for the model validator (src.modeling.predict export-pickle).
func (m *VialPipeline) Train(
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Directory {
	return m.PythonEnv(source).
		// .git is not copied into the container, and without it `dvc pull`
		// refuses to run, so the metadata CSVs would be missing.
		WithExec([]string{"dvc", "config", "--local", "core.no_scm", "true"}).
		WithExec([]string{"dvc", "pull"}).
		WithExec([]string{"python", "-m", "src.dataset"}).
		WithExec([]string{"python", "-m", "src.features"}).
		WithExec([]string{"python", "-m", "src.modeling.train"}).
		WithExec([]string{"python", "-m", "src.modeling.predict", "export-pickle"}).
		Directory("/src/artifacts")
}

// Python container with the project's dependencies installed and the source mounted
func (m *VialPipeline) PythonEnv(
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
) *dagger.Container {
	return dag.Container().
		From(pythonImage).
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("vial-pip")).
		WithExec([]string{
			"pip", "install",
			"torch==" + torchVersion,
			"torchvision==" + torchvisionVersion,
			"--index-url", torchIndexURL,
		}).
		// Dependencies come from pyproject.toml. Only that file is copied at this
		// point, so code changes don't invalidate the install layer. torch is
		// already installed above, so the pinned version is kept.
		WithFile("/src/pyproject.toml", source.File("pyproject.toml")).
		WithExec([]string{"sh", "-c",
			`python -c "import tomllib; print('\n'.join(tomllib.load(open('/src/pyproject.toml', 'rb'))['project']['dependencies']))" > /tmp/requirements.txt`,
		}).
		WithExec([]string{"pip", "install", "-r", "/tmp/requirements.txt", "pytest", "fastapi", "uvicorn", "httpx"}).
		WithDirectory("/src", source).
		WithWorkdir("/src").
		// The code is split between src/ (package) and the repo root (serving/),
		// so both go on the import path until the layout is unified.
		WithEnvVariable("PYTHONPATH", "/src/src:/src")
}

// Train the model and build the serving image with it (Dockerfile).
// The image holds artifacts/model.pkl, the same file the model validator checks.
//
// Try it locally: dagger call image --tag dev as-service up --ports 5001:5001
func (m *VialPipeline) Image(
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
	// Model version shown by /version, for example the commit SHA
	// +default="dev"
	tag string,
) *dagger.Container {
	return source.
		WithDirectory("artifacts", m.Train(source)).
		DockerBuild(dagger.DirectoryDockerBuildOpts{
			BuildArgs: []dagger.BuildArg{{Name: "MODEL_VERSION", Value: tag}},
		})
}

// Train, build the serving image and push it to GitHub Container Registry
func (m *VialPipeline) Publish(
	ctx context.Context,
	// Project root.
	// +defaultPath="/"
	// +ignore=[".git", ".venv", "**/__pycache__", "**/*.egg-info", "data/images/raw", "data/test/*.jpg", "artifacts", "mlflow-state", "models"]
	source *dagger.Directory,
	// Registry owner, lowercase (ghcr.io/<owner>/model-serve)
	owner string,
	// Image tag, for example the commit SHA
	tag string,
	// GitHub username used to log in to ghcr.io
	username string,
	// Token that is allowed to write packages
	token *dagger.Secret,
) (string, error) {
	address := "ghcr.io/" + owner + "/model-serve:" + tag
	return m.Image(source, tag).
		WithRegistryAuth("ghcr.io", username, token).
		Publish(ctx, address)
}
