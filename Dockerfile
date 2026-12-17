# The hosted page (a Hugging Face Docker Space). ffmpeg, yt-dlp and Deno all come from PyPI wheels
# (imageio-ffmpeg, yt-dlp, deno), so no system packages are needed.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MARKOVINOFF_HOME=/home/user/data \
    MARKOVINOFF_YOUTUBE=0
WORKDIR /home/user/app

COPY --chown=user pyproject.toml README.md LICENSE ./
COPY --chown=user src ./src
RUN pip install --no-cache-dir --user .

EXPOSE 7860
CMD ["markovinoff", "--host", "0.0.0.0", "--port", "7860", "--no-browser"]
