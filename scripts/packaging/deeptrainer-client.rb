class DeeptrainerClient < Formula
  desc "Run a paired DeepTrainer inference worker on CPU with PyTorch"
  homepage "https://github.com/bulyaki/DeepTrainer"
  license "Apache-2.0"
  head "https://github.com/bulyaki/DeepTrainer.git", branch: "main"

  depends_on "rust" => :build
  depends_on "uv" => :build
  depends_on arch: :arm64
  depends_on :macos
  depends_on "python@3.12"

  allow_network_access! :build

  def install
    venv = libexec/"venv"
    python = venv/"bin/python"
    site = venv/"lib/python3.12/site-packages"
    ENV["UV_PYTHON_DOWNLOADS"] = "never"
    ENV["UV_LINK_MODE"] = "copy"
    ENV["UV_NO_CACHE"] = "1"
    system "uv", "venv", "--python", "python3.12", venv
    system "uv", "pip", "install", "--python", python, "--only-binary", ":all:", "-r", "requirements-client.txt"

    mktemp do
      work = Pathname.pwd
      cd buildpath do
        system python, "-I", "-B", "scripts/build_native.py", work
      end
      site.install work/"python/_deeptrainer_native.so"
    end
    modules = %w[__init__ bonjour client common discovery fleet host inference models moe moe_model
                 moe_placement native pairing pipeline real rotary worker]
    modules.each { |name| (libexec/"app/deeptrainer").install "deeptrainer/#{name}.py" }
    (libexec/"app/requirements").install "requirements/DeepTrainer-Test-Vectors.json"
    (site/"deeptrainer.pth").write (libexec/"app").relative_path_from(site).to_s + "\n"
    libexec.install "LICENSE", "NOTICE", "THIRD_PARTY.md", "requirements-client.txt"
    bin.mkpath
    (bin/"deeptrainer-client").write <<~SH
      #!/bin/sh
      exec "#{python}" -I -B -m deeptrainer.client "$@"
    SH
    (bin/"deeptrainer-client").chmod 0755
  end

  service do
    run [opt_bin/"deeptrainer-client", "serve"]
    keep_alive crashed: true
    process_type :background
  end

  def caveats
    <<~EOS
      Installation leaves the client stopped. Configure limits and request a private invitation:
        deeptrainer-client pair --memory-mib 2048 --disk-mib 8192
        deeptrainer-client invite
      For LAN use, add --bind <local-IP> --allow-network to the pair command.
      Run deeptrainer-client serve or opt in with brew services start deeptrainer-client.
    EOS
  end

  test do
    cli = %("#{bin}/deeptrainer-client" --root "#{testpath}/client")
    assert_match "not configured", shell_output("#{cli} serve 2>&1", 2)
    pair = shell_output("#{cli} pair --memory-mib 256 --disk-mib 512")
    token = (testpath/"client/pairing-token.txt").read.strip
    refute_includes pair, token
    assert_equal 256, JSON.parse(pair)["memory_mib"]
    shell_output("#{cli} unpair")
    refute_predicate testpath/"client/identity.pem", :exist?
    system libexec/"venv/bin/python", "-I", "-B", "-c", <<~PYTHON
      from importlib.util import find_spec
      from deeptrainer.common import tiny
      from safetensors.torch import load, save
      from deeptrainer.native import runtime
      from deeptrainer import discovery, moe
      assert all(find_spec(name) is None for name in ("PySide6", "deeptrainer.desktop", "transformers", "onnx"))
      assert runtime() and load(save(tiny()[1]))["tokens"].shape == (16, 8)
    PYTHON
  end
end
