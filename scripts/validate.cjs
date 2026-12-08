const fs=require('fs'); const validator=require('gltf-validator');
validator.validateBytes(new Uint8Array(fs.readFileSync(process.argv[2]))).then(r=>{console.log(JSON.stringify(r,null,2));process.exit(r.issues.numErrors?1:0)}).catch(e=>{console.error(e);process.exit(1)});
