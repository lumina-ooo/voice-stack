# Voxtral 4B TTS-2603 — Available Voices

The model ships 20 reference voice embeddings (each a `voice_embedding/<name>.pt`
tensor in the model dir).  They are passed to the OpenAI-compatible
`POST /v1/audio/speech` endpoint via the `voice` field.

| Voice            | Language | Gender | Notes                       |
|------------------|----------|--------|-----------------------------|
| `casual_male`    | EN       | M      | Generic casual male         |
| `casual_female`  | EN       | F      | Generic casual female       |
| `cheerful_female`| EN       | F      | Upbeat / cheerful           |
| `neutral_male`   | EN       | M      | Neutral / studio narrator   |
| `neutral_female` | EN       | F      | Neutral / studio narrator   |
| `fr_male`        | FR       | M      | French male                 |
| `fr_female`      | FR       | F      | French female               |
| `es_male`        | ES       | M      | Spanish male                |
| `es_female`      | ES       | F      | Spanish female              |
| `de_male`        | DE       | M      | German male                 |
| `de_female`      | DE       | F      | German female               |
| `it_male`        | IT       | M      | Italian male                |
| `it_female`      | IT       | F      | Italian female              |
| `pt_male`        | PT       | M      | Portuguese male             |
| `pt_female`      | PT       | F      | Portuguese female           |
| `nl_male`        | NL       | M      | Dutch male                  |
| `nl_female`      | NL       | F      | Dutch female                |
| `hi_male`        | HI       | M      | Hindi male                  |
| `hi_female`      | HI       | F      | Hindi female                |
| `ar_male`        | AR       | M      | Arabic male                 |

The full set is also enumerable at runtime via:

```bash
curl -s http://127.0.0.1:30231/v1/audio/voices
```

License: voice references are CC-BY-NC-4.0 (model inherits the same).
