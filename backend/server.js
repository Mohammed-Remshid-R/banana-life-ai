import express from "express";
import cors from "cors";
import multer from "multer";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { spawn } from "child_process";


const __filename =
  fileURLToPath(import.meta.url);

const __dirname =
  path.dirname(__filename);


const app = express();

const PORT = process.env.PORT || 10000;


app.use(cors());

app.use(express.json());


const frontendBuild =
  path.join(__dirname, "..", "frontend", "dist");


const uploadDirectory =
  path.join(__dirname, "uploads");


if (!fs.existsSync(uploadDirectory)) {

  fs.mkdirSync(
    uploadDirectory,
    { recursive: true }

  );

}


const storage =
  multer.diskStorage({

    destination: (
      req,
      file,
      cb
    ) => {

      cb(null, uploadDirectory);

    },

    filename: (
      req,
      file,
      cb
    ) => {

      const extension =
        path.extname(file.originalname);

      cb(
        null,
        `banana_${Date.now()}${extension}`
      );

    }

  });


const upload =
  multer({

    storage,

    limits: {
      fileSize: 10 * 1024 * 1024
    },

    fileFilter: (
      req,
      file,
      cb
    ) => {

      const allowed = [
        "image/jpeg",
        "image/png",
        "image/webp"
      ];

      if (
        allowed.includes(file.mimetype)
      ) {

        cb(null, true);

      } else {

        cb(
          new Error(
            "Only JPG, PNG and WEBP images are supported."
          )
        );

      }

    }

  });


app.get(
  "/api/health",
  (req, res) => {

    res.json({
      status: "ok",
      service: "Banana Life AI"
    });

  }
);


app.post(
  "/api/analyze",
  upload.single("image"),
  async (req, res) => {

    if (!req.file) {

      return res.status(400).json({
        error: "No image uploaded."
      });

    }


    const imagePath =
      req.file.path;


    try {

      const result =
        await runPythonPrediction(
          imagePath
        );


      res.json(result);

    } catch (error) {

      console.error(error);

      res.status(500).json({
        error:
          "AI analysis failed."
      });

    } finally {

      setTimeout(() => {

        fs.unlink(
          imagePath,
          () => {}
        );

      }, 1000);

    }

  }
);


function runPythonPrediction(
  imagePath
) {

  return new Promise(
    (resolve, reject) => {

      const projectRoot =
        path.resolve(
          __dirname,
          ".."
        );


      const scriptPath =
        path.join(
          projectRoot,
          "scripts",
          "predict_banana.py"
        );


      const python =
        spawn(
          "python",
          [
            scriptPath,
            "--image",
            imagePath,
            "--json"
          ],
          {
            cwd: projectRoot
          }
        );


      let stdout = "";

      let stderr = "";


      python.stdout.on(
        "data",
        (data) => {

          stdout += data.toString();

        }
      );


      python.stderr.on(
        "data",
        (data) => {

          stderr += data.toString();

        }
      );


      python.on(
        "close",
        (code) => {

          try {

            let jsonStr = stdout.trim();

            const firstBrace = jsonStr.indexOf("{");
            const lastBrace = jsonStr.lastIndexOf("}");

            if (firstBrace !== -1 && lastBrace > firstBrace) {
              jsonStr = jsonStr.substring(
                firstBrace,
                lastBrace + 1
              );
            }

            const result =
              JSON.parse(jsonStr);

            resolve(result);

          } catch (error) {

            console.error(
              "Python output:",
              stdout
            );

            console.error(
              "Python stderr:",
              stderr
            );

            reject(
              new Error(
                code !== 0
                  ? (stderr || "Python inference failed.")
                  : "Invalid JSON returned by Python."
              )
            );

          }

        }
      );

    }
  );
}


app.use(express.static(frontendBuild));


app.get("*", (req, res) => {
  res.sendFile(
    path.join(frontendBuild, "index.html")
  );
});


app.use(
  (
    err,
    req,
    res,
    next
  ) => {

    console.error(err);

    res.status(400).json({
      error:
        err.message ||
        "Request failed."
    });

  }
);


app.listen(
  PORT,
  "0.0.0.0",
  () => {

    console.log(
      `🍌 Banana Life AI backend running on http://localhost:${PORT}`
    );

  }
);
