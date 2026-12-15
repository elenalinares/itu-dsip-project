// Pipeline for the vial classifier: runs the project's steps in containers.
//
// Each step is a Dagger function, so it runs the same way on a laptop
// (`dagger call <function>`) and in GitHub Actions.

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"dagger/vial-pipeline/internal/dagger"
)

const (
	pythonImage = "python:3.13-slim"
	// Same versions as the reference run in docs/baseline.md. CPU wheels keep
	// the image small; training does not use a GPU.
	torchVersion       = "2.14.1"
	torchvisionVersion = "0.29.1"
	torchIndexURL      = "https://download.pytorch.org/whl/cpu"

	azureCLIImage = "mcr.microsoft.com/azure-cli:2.94.1"
	// How long Deploy waits for the new revision to serve the new model
	deployTimeout = 5 * time.Minute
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

// Deploy a published image to Azure Container Apps and return the endpoint URL
//
// Logs in with a service principal and points the container app to the new
// image, which creates a new revision. Then it waits until the endpoint
// reports the new model version on /version and answers ok on /health.
//
// +cache="never"
func (m *VialPipeline) Deploy(
	ctx context.Context,
	// Full image address, for example ghcr.io/<owner>/model-serve:<commit SHA>
	image string,
	// Version the new revision must report on /version (the image tag)
	modelVersion string,
	// Resource group of the container app
	resourceGroup string,
	// Azure subscription ID
	subscription string,
	// Service principal application (client) ID
	clientId string,
	// Service principal tenant ID
	tenantId string,
	// Service principal secret
	clientSecret *dagger.Secret,
	// Name of the container app
	// +default="model-serve"
	app string,
) (string, error) {
	fqdn, err := dag.Container().
		From(azureCLIImage).
		// Install the containerapp extension without asking if it is missing
		WithEnvVariable("AZURE_EXTENSION_USE_DYNAMIC_INSTALL", "yes_without_prompt").
		WithEnvVariable("AZURE_CLIENT_ID", clientId).
		WithEnvVariable("AZURE_TENANT_ID", tenantId).
		WithSecretVariable("AZURE_CLIENT_SECRET", clientSecret).
		// A deploy must always run, never come from the cache
		WithEnvVariable("CACHE_BUSTER", time.Now().String()).
		// This CLI version takes the service principal as --username/--password.
		// --password=... keeps a secret that starts with "-" from being read as a flag.
		WithExec([]string{"sh", "-c",
			`az login --service-principal --username "$AZURE_CLIENT_ID" --password="$AZURE_CLIENT_SECRET" --tenant "$AZURE_TENANT_ID" --output none`,
		}).
		WithExec([]string{"az", "account", "set", "--subscription", subscription}).
		WithExec([]string{
			"az", "containerapp", "update",
			"--name", app,
			"--resource-group", resourceGroup,
			"--image", image,
			"--query", "properties.configuration.ingress.fqdn",
			"--output", "tsv",
		}).
		Stdout(ctx)
	if err != nil {
		return "", err
	}
	fqdn = strings.TrimSpace(fqdn)
	if fqdn == "" {
		return "", fmt.Errorf("container app %s has no public endpoint", app)
	}

	url := "https://" + fqdn
	if err := waitForModel(ctx, url, modelVersion); err != nil {
		return "", err
	}
	return url, nil
}

// Poll the endpoint until /version reports modelVersion and /health is ok.
// The old revision keeps answering until the new one is ready.
func waitForModel(ctx context.Context, url, modelVersion string) error {
	client := &http.Client{Timeout: 10 * time.Second}
	deadline := time.Now().Add(deployTimeout)
	last := "no answer"

	for time.Now().Before(deadline) {
		served, err := servedVersion(client, url)
		if err != nil {
			last = err.Error()
		} else if served != modelVersion {
			last = "still serving version " + served
		} else if resp, err := client.Get(url + "/health"); err != nil {
			last = err.Error()
		} else {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
			last = fmt.Sprintf("/health answered %d", resp.StatusCode)
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(10 * time.Second):
		}
	}
	return fmt.Errorf("%s did not serve version %s within %s: %s", url, modelVersion, deployTimeout, last)
}

func servedVersion(client *http.Client, url string) (string, error) {
	resp, err := client.Get(url + "/version")
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("/version answered %d", resp.StatusCode)
	}
	var body struct {
		ModelVersion string `json:"model_version"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return "", err
	}
	return body.ModelVersion, nil
}
