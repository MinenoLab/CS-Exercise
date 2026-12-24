export interface MaskSave {width:number;height:number;classes:number[];owners:number[];objects:Record<string,number>;class_set:string;expected_revision:string|null;}
export interface SessionUser {id:string;display_name:string;active:number;system_admin:number;can_create_projects:number;}
export interface Media {project_id:string;media_id:string;name:string;width:number;height:number;frame_count:number;fps:number;}
